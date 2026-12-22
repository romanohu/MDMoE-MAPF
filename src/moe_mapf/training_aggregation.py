"""Online correction collection and supervision bookkeeping."""

import numpy as np
import torch
from tqdm import tqdm

from moe_mapf.expert_instances import grid_config_from_observations
from moe_mapf.features import get_pyg_datalist_from_one_instance
from moe_mapf.fixed_evaluation import realize_scenario
from moe_mapf.grid_config_generator import generate_grid_config_from_env
from moe_mapf.instance_split import instance_id
from moe_mapf.run_planners import run_full_horizon_planner as run_expert
from moe_mapf.run_planners import run_neural_policy as run_model
from moe_mapf.supervision import align_online_supervision
from moe_mapf.training_instances import eligible_training_instance


def extend_online_supervision(
    target,
    samples,
    *,
    masked_base: bool,
    target_vec_base: bool = False,
):
    """Normalize online samples before adding them to a live training buffer."""
    samples = align_online_supervision(
        samples,
        masked_base=masked_base,
        target_vec_base=target_vec_base,
    )
    target.extend(samples)
    return samples


def training_dataset_size(meta, dataloader_train, dagger_samples, *, streaming):
    """Return the effective training size after online DAgger data."""
    if streaming:
        return int(meta["split"]["num_configurations"]["train"]) + len(dagger_samples)
    return len(dataloader_train.dataset)


def collected_supervision(meta, seed):
    """Return a masker for freshly collected data, or None.

    A masked dataset carries a per-node ``loss_mask``; data the online expert
    collects during the run does not, and a batch cannot mix the two.  When the
    base set is masked, corrections are masked by the same policy so the epoch
    stays consistent -- and so the redundant "already on the goal" supervision
    is dropped there too.
    """
    supervision = meta.get("supervision")
    if supervision is None:
        return None
    policy = supervision.get("policy")
    if policy != "goal_stay_keep_ratio":
        raise ValueError("unsupported supervision policy")
    from moe_mapf.supervision import apply_goal_stay_loss_mask, goal_stay_nodes

    keep_ratio = float(supervision["goal_stay_keep_ratio"])
    obs_radius = int(meta["obs_radius"])
    channels = meta["feature_channels"]
    generator = torch.Generator().manual_seed(int(seed))

    def mask(samples):
        for sample in samples:
            apply_goal_stay_loss_mask(
                sample,
                goal_stay_nodes(
                    sample, obs_radius=obs_radius, feature_channels=channels
                ),
                keep_ratio=keep_ratio,
                generator=generator,
            )
        return samples

    return mask


def rollout_succeeded(all_terminated) -> bool:
    """Return whether every agent succeeded on the final rollout step."""
    if not all_terminated:
        return False
    final_step = all_terminated[-1]
    if isinstance(final_step, (bool, np.bool_)):
        return bool(final_step)
    try:
        results = list(final_step)
    except TypeError:
        return bool(final_step)
    return bool(results) and all(results)


def validate_online_evaluation_start_epoch(value: object) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError("online_evaluation.start_epoch must be a positive integer")
    return value


def should_run_online_evaluation(
    *, enabled: bool, epoch: int, start_epoch: int, every_epoch: int
) -> bool:
    return bool(enabled and epoch >= start_epoch and epoch % every_epoch == 0)


def collect_fresh_corrections(
    *,
    model,
    expert,
    grid_config_generator,
    online_evaluation,
    quality_expert,
    obs_radius,
    communication_radius,
    feature_channels,
    heldout_ids,
    stats,
    quality_sink,
    failure_sink,
):
    """Collect fresh failure/quality corrections, preserving their origin IDs."""
    oe = online_evaluation
    progress = tqdm(
        range(oe.num_samples if oe.dataset_aggregation else 0),
        desc="online-collect", leave=False,
    )
    for i in progress:
        grid_config = grid_config_generator(
            np.random.randint(np.iinfo(np.int64).max)
        )
        if grid_config is None:
            stats["oe/num_generation_failure"] += 1
            continue
        grid_config = realize_scenario(
            grid_config, horizon=int(grid_config.max_episode_steps)
        ).grid_config
        origin_id = instance_id(
            grid_config.map, grid_config.agents_xy, grid_config.targets_xy
        )
        if origin_id in heldout_ids:
            continue
        env, acts, obss, terms = run_model(
            model,
            grid_config,
            **oe.run_model,
        )
        stats["oe/num_evaluated"] += 1
        if rollout_succeeded(terms):
            stats["oe/num_model_success"] += 1
            # HMAGAT relabels a solved-but-inefficient rollout from states
            # the policy itself reached, in the same loop that relabels
            # failures, so both land in one aggregated dataset.
            if (
                oe.dataset_aggregation
                and quality_expert is not None
                and quality_expert.wants_reference_solve()
            ):
                _, reference_actions, _, reference_terms = run_expert(
                    expert, grid_config
                )
                if not rollout_succeeded(reference_terms):
                    stats["oe/num_quality_reference_failure"] += 1
                else:
                    snapshots = quality_expert.snapshots_for(
                        len(acts), len(reference_actions)
                    )
                    if snapshots:
                        stats["oe/num_quality_instances"] += 1
                    for step, budget in snapshots:
                        _, acts3, obss3, terms3 = run_expert(
                            expert,
                            grid_config_from_observations(
                                obss[step], grid_config, budget
                            ),
                        )
                        if not rollout_succeeded(terms3):
                            # A snapshot the expert cannot beat ends the
                            # sequence; later ones are only harder.
                            break
                        if not eligible_training_instance(
                            obss3[0], obs_radius,
                            parent_instance_id=origin_id, heldout_ids=heldout_ids,
                        ):
                            continue
                        pyg_data = get_pyg_datalist_from_one_instance(
                            (obss3, acts3, terms3),
                            obs_radius=obs_radius,
                            communication_radius=communication_radius,
                            feature_channels=feature_channels,
                            parent_instance_id=origin_id,
                        )
                        if not pyg_data:
                            continue
                        quality_sink(pyg_data)
                        stats["oe/num_new_configurations"] += len(pyg_data)
                        stats["oe/num_quality_configurations"] += len(pyg_data)
        elif oe.dataset_aggregation:
            stats["oe/num_model_failure"] += 1
            env2, acts2, obss2, terms2 = run_expert(
                expert, generate_grid_config_from_env(env)
            )
            if rollout_succeeded(terms2) and eligible_training_instance(
                obss2[0], obs_radius,
                parent_instance_id=origin_id, heldout_ids=heldout_ids,
            ):
                stats["oe/num_expert_success"] += 1
                pyg_data = get_pyg_datalist_from_one_instance(
                    (obss2, acts2, terms2),
                    obs_radius=obs_radius,
                    communication_radius=communication_radius,
                    feature_channels=feature_channels,
                    parent_instance_id=origin_id,
                )
                if pyg_data:
                    stats["oe/num_new_instances"] += 1
                    stats["oe/num_new_configurations"] += len(pyg_data)
                    failure_sink(pyg_data)
            else:
                stats["oe/num_expert_failure"] += 1
        else:
            stats["oe/num_model_failure"] += 1
        stats["oe/success_rate"] = (
            stats["oe/num_model_success"] / stats["oe/num_evaluated"]
        )
        progress.set_postfix(
            ms=stats["oe/num_model_success"],
            mf=stats["oe/num_model_failure"],
            es=stats["oe/num_expert_success"],
            ef=stats["oe/num_expert_failure"],
            ni=stats["oe/num_new_instances"],
            nc=stats["oe/num_new_configurations"],
        )
