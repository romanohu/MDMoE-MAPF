"""Fine-tune a native MAPF policy with grouped PL-prefix or categorical PPO."""

from __future__ import annotations

import math
from numbers import Integral, Real
from pathlib import Path

import hydra
import numpy as np
import torch
import yaml
from hydra.utils import instantiate
from loguru import logger
from omegaconf import OmegaConf

from moe_mapf.hydra_run import register_hydra_run_id_resolver
from moe_mapf.inference import NeuralPlanner, build_planner
from moe_mapf.models import MODEL_REGISTRY, ExpertMoEPlanner
from moe_mapf.policy_rl import (
    collect_rollout_group,
    update_policy_from_rollouts,
    validate_likelihood_mode,
    validate_policy,
)
from moe_mapf.training_checkpoints import (
    should_save_epoch_weights,
    validate_save_last_n_epochs,
)
from moe_mapf.utils import set_global_seeds


register_hydra_run_id_resolver()


_SEED_MAX = np.iinfo(np.int64).max


def _positive_integer(cfg, name: str) -> int:
    value = OmegaConf.select(cfg, name)
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _finite_number(cfg, name: str, *, positive: bool) -> float:
    value = OmegaConf.select(cfg, name)
    qualifier = "positive" if positive else "non-negative"
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be finite and {qualifier}")
    value = float(value)
    if not math.isfinite(value) or (value <= 0 if positive else value < 0):
        raise ValueError(f"{name} must be finite and {qualifier}")
    return value


def _validate_policy_rl_config(cfg) -> None:
    freeze_experts = cfg.get("freeze_experts", None)
    if freeze_experts is not None and not isinstance(freeze_experts, bool):
        raise ValueError("freeze_experts must be bool or null")
    planner_cfg = cfg.planner
    if str(planner_cfg.type) != "neural":
        raise ValueError("policy RL requires a repository-native neural planner")
    if str(planner_cfg.sampling) != "probabilistic":
        raise ValueError("policy RL requires probabilistic sampling")
    mode = validate_likelihood_mode(cfg.get("likelihood_mode", "pibt_prefix"))
    shielding = planner_cfg.collision_shielding
    if shielding not in ("pibt", "naive"):
        raise ValueError("collision_shielding must be 'pibt' or 'naive'")
    if mode == "pibt_prefix" and shielding != "pibt":
        raise ValueError("pibt_prefix requires PIBT collision shielding")

    checkpoint = Path(str(planner_cfg.fpath))
    if str(checkpoint).endswith("_jit.pt") or checkpoint.suffix == ".jit":
        raise ValueError("policy RL does not support TorchScript checkpoints")
    if not checkpoint.is_file():
        raise ValueError(f"policy checkpoint is not a file: {checkpoint}")
    sidecar = Path(f"{checkpoint}_hypra.yaml")
    if not sidecar.is_file():
        raise ValueError(f"policy checkpoint is missing its sidecar: {sidecar}")
    model_type = str(planner_cfg.model_type)
    if model_type not in MODEL_REGISTRY:
        raise ValueError(
            f"unknown model {model_type!r}, valid: {sorted(MODEL_REGISTRY)}"
        )

    for name in (
        "num_epochs",
        "num_groups_per_epoch",
        "rollouts_per_group",
        "num_val_instances",
        "val_rollouts_per_instance",
        "max_episode_steps",
        "updates_per_epoch",
        "minibatch_rollouts",
        "graph_chunk_steps",
    ):
        _positive_integer(cfg, name)
    for name in (
        "planner.sampling_temperature",
        "ppo.clip_epsilon",
        "optimizer.lr",
        "max_grad_norm",
    ):
        _finite_number(cfg, name, positive=True)
    for name in ("reference_kl_coef", "entropy_coef"):
        _finite_number(cfg, name, positive=False)
    validate_save_last_n_epochs(cfg.checkpoint.save_last_n_epochs)
    tie_break_scale = _finite_number(cfg, "tie_break_scale", positive=False)
    if tie_break_scale >= 1.0:
        raise ValueError("tie_break_scale must be in [0, 1)")


def _resolved_planner_config(cfg) -> dict:
    planner_cfg = dict(OmegaConf.to_container(cfg.planner, resolve=True))
    planner_cfg.pop("name", None)
    planner_cfg["device"] = str(cfg.device)
    return planner_cfg


def build_policy_rl_components(
    cfg,
) -> tuple[NeuralPlanner, torch.nn.Module, torch.optim.Optimizer]:
    """Build one trainable native policy, its frozen reference, and optimizer."""

    _validate_policy_rl_config(cfg)
    planner_cfg = _resolved_planner_config(cfg)
    planner = build_planner(planner_cfg)
    reference_planner = build_planner(planner_cfg)
    if not isinstance(planner, NeuralPlanner) or not isinstance(
        reference_planner, NeuralPlanner
    ):
        raise ValueError("policy RL requires NeuralPlanner instances")

    reference_model = reference_planner.model
    expected_type = MODEL_REGISTRY[str(cfg.planner.model_type)]
    if not isinstance(planner.model, expected_type) or not isinstance(
        reference_model, expected_type
    ):
        raise ValueError("reconstructed model type does not match planner.model_type")
    if type(planner.model) is not type(reference_model):
        raise ValueError("trainable and reference model types do not match")
    if planner.obs_radius != reference_planner.obs_radius:
        raise ValueError("trainable and reference observation radii do not match")
    if planner.communication_radius != reference_planner.communication_radius:
        raise ValueError("trainable and reference communication radii do not match")
    if planner.feature_channels != reference_planner.feature_channels:
        raise ValueError("trainable and reference feature channels do not match")

    freeze_experts = cfg.get("freeze_experts", None)
    if freeze_experts is not None:
        if (
            not isinstance(planner.model, ExpertMoEPlanner)
            or planner.model.combine != "router"
        ):
            raise ValueError(
                "freeze_experts override requires a router ExpertMoEPlanner"
            )
        planner.model.freeze_experts = freeze_experts

    if (
        isinstance(planner.model, ExpertMoEPlanner)
        and planner.model.combine == "router"
        and not planner.model.freeze_experts
        and freeze_experts is not False
    ):
        raise ValueError("joint expert RL requires explicit freeze_experts=false")

    planner.model.eval()
    for parameter in planner.model.parameters():
        parameter.requires_grad_(True)
    if isinstance(planner.model, ExpertMoEPlanner):
        if planner.model.freeze_experts:
            planner.model._freeze_experts()
    reference_model.eval()
    for parameter in reference_model.parameters():
        parameter.requires_grad_(False)
    trainable_parameters = [
        parameter for parameter in planner.model.parameters() if parameter.requires_grad
    ]
    optimizer = instantiate(cfg.optimizer, trainable_parameters)
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise ValueError("optimizer config must instantiate a torch optimizer")
    return planner, reference_model, optimizer


def _make_grid_config(grid_generator, seed: int):
    grid_config = grid_generator(int(seed))
    if grid_config is None:
        raise RuntimeError(f"could not generate policy RL instance {seed}")
    return grid_config


def _draw_seeds(generator: np.random.Generator, count: int) -> list[int]:
    return [int(value) for value in generator.integers(_SEED_MAX, size=count)]


def _mean(values) -> float:
    values = list(values)
    return float(sum(values) / len(values))


def train_policy_rl(cfg, log_dir: Path, grid_generator=None) -> list[dict[str, float]]:
    """Run grouped policy fine-tuning and return one metric row per epoch."""

    _validate_policy_rl_config(cfg)
    likelihood_mode = validate_likelihood_mode(cfg.get("likelihood_mode", "pibt_prefix"))
    logger.info(
        f"policy RL likelihood_mode={likelihood_mode}, "
        f"collision_shielding={cfg.planner.collision_shielding}"
    )
    if likelihood_mode == "categorical" and cfg.planner.collision_shielding == "pibt":
        logger.warning(
            "Categorical likelihood of PIBT-selected actions is an approximate ablation, "
            "not the likelihood of the PIBT action distribution."
        )
    save_last_n_epochs = int(cfg.checkpoint.save_last_n_epochs)
    set_global_seeds(int(cfg.seed))
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    if grid_generator is None:
        grid_generator = instantiate(cfg.grid_config)
    planner, reference_model, optimizer = build_policy_rl_components(cfg)

    seed_generator = np.random.default_rng(int(cfg.seed))
    validation_instance_seeds = _draw_seeds(
        seed_generator, int(cfg.num_val_instances)
    )
    validation_sampling_seeds = _draw_seeds(
        seed_generator,
        int(cfg.num_val_instances) * int(cfg.val_rollouts_per_instance),
    )
    history = []
    best_metric = None

    validation_grid_configs = []
    for instance_seed in validation_instance_seeds:
        grid_config = _make_grid_config(grid_generator, instance_seed)
        validation_grid_configs.extend(
            [grid_config] * int(cfg.val_rollouts_per_instance)
        )

    for epoch in range(1, int(cfg.num_epochs) + 1):
        planner.model.eval()
        rollout_groups = []
        for instance_seed in _draw_seeds(seed_generator, int(cfg.num_groups_per_epoch)):
            grid_config = _make_grid_config(grid_generator, instance_seed)
            rollout_groups.append(
                collect_rollout_group(
                    planner,
                    reference_model,
                    grid_config,
                    pibt_sampling_seeds=_draw_seeds(
                        seed_generator, int(cfg.rollouts_per_group)
                    ),
                    max_episode_steps=int(cfg.max_episode_steps),
                    tie_break_scale=float(cfg.tie_break_scale),
                    likelihood_mode=likelihood_mode,
                )
            )
        rollouts = [rollout for group in rollout_groups for rollout in group.rollouts]
        update_metrics = update_policy_from_rollouts(
            planner.model,
            optimizer,
            rollouts,
            device=str(cfg.device),
            sampling_temperature=float(cfg.planner.sampling_temperature),
            clip_epsilon=float(cfg.ppo.clip_epsilon),
            reference_kl_coef=float(cfg.reference_kl_coef),
            entropy_coef=float(cfg.entropy_coef),
            updates_per_epoch=int(cfg.updates_per_epoch),
            minibatch_rollouts=int(cfg.minibatch_rollouts),
            graph_chunk_steps=int(cfg.graph_chunk_steps),
            max_grad_norm=float(cfg.max_grad_norm),
            shuffle_seed=_draw_seeds(seed_generator, 1)[0],
            likelihood_mode=likelihood_mode,
        )
        validation_metrics = validate_policy(
            planner,
            reference_model,
            validation_grid_configs,
            pibt_sampling_seeds=validation_sampling_seeds,
            max_episode_steps=int(cfg.max_episode_steps),
            tie_break_scale=float(cfg.tie_break_scale),
            likelihood_mode=likelihood_mode,
        )

        row = {
            "epoch": epoch,
            "train_success_rate": _mean(float(rollout.success) for rollout in rollouts),
            "train_mean_steps": _mean(float(rollout.num_steps) for rollout in rollouts),
            "train_mean_final_on_goal_fraction": _mean(
                rollout.final_on_goal_fraction for rollout in rollouts
            ),
            "train_mean_score": _mean(rollout.score for rollout in rollouts),
            **{name: float(value) for name, value in update_metrics.items()},
            **{
                f"val_{name}": float(value)
                for name, value in validation_metrics.items()
            },
        }
        history.append(row)
        planner.model.save(log_dir / "last.pt")
        if should_save_epoch_weights(epoch, cfg.num_epochs, save_last_n_epochs):
            planner.model.save(log_dir / f"epoch_{epoch}.pt")
        candidate_metric = (
            row["val_success_rate"],
            -row["val_mean_success_steps"],
        )
        if best_metric is None or candidate_metric > best_metric:
            best_metric = candidate_metric
            planner.model.save(log_dir / "success_best.pt")
        (log_dir / "history.yaml").write_text(
            yaml.safe_dump(history, sort_keys=False), encoding="utf-8"
        )
        logger.info(
            "epoch={} train_success={:.3f} val_success={:.3f} "
            "val_reference_kl={:.4f} policy_loss={:.4f}",
            epoch,
            row["train_success_rate"],
            row["val_success_rate"],
            row["val_mean_reference_kl"],
            row["policy_loss"],
        )
    return history


@hydra.main(version_base=None, config_path="conf", config_name="train_policy_rl")
def main(cfg):
    log_dir = Path(hydra.core.hydra_config.HydraConfig.get()["runtime"]["output_dir"])
    train_policy_rl(cfg, log_dir=log_dir)


if __name__ == "__main__":
    main()
