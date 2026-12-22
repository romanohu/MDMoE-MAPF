"""Evaluate any MAPF policy through one unified entry."""

import time
from contextlib import ExitStack
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import yaml
from hydra.core.override_parser.overrides_parser import OverridesParser
from hydra.utils import instantiate
from loguru import logger
from omegaconf import OmegaConf
from tqdm import tqdm

from moe_mapf.eval_results import (
    build_num_agents_eval_schedule,
    build_num_agents_targets,
    instance_id_from_observations,
    planner_base_name,
    selected_evaluation_name,
)
from moe_mapf.eval_reporting import summarize_official
from moe_mapf.fixed_evaluation import load_fixed_eval_set
from moe_mapf.hydra_run import register_hydra_run_id_resolver
from moe_mapf.inference import NeuralPlanner, build_planner
from moe_mapf.inference_timing import InferenceTiming
from moe_mapf.movingai_random512 import MovingAIRandom512EvaluationSuite
from moe_mapf.run_planners import (
    RolloutMetrics,
    run_planner,
)
from moe_mapf.router_usage import RouterUsagePlanner, record_router_usage
from moe_mapf.utils import set_global_seeds


register_hydra_run_id_resolver()


def validate_fixed_overrides(cfg, hydra_cfg, fixed_set):
    """Only explicit task overrides may conflict with saved population settings."""
    settings = OmegaConf.create(fixed_set.settings)
    missing = object()
    overrides = OverridesParser.create().parse_overrides(
        hydra_cfg.get("overrides", {}).get("task", [])
    )
    for override in overrides:
        fields = [(override.key_or_group, override.value())]
        while fields:
            key, given = fields.pop()
            if (key == "grid_config" or key.startswith("grid_config.")) and isinstance(given, dict):
                fields.extend((f"{key}.{name}", value) for name, value in given.items())
                continue
            if key == "grid_config":
                value = hydra_cfg["runtime"]["choices"].get("grid_config")
                expected = fixed_set.settings["grid_config_name"]
            elif key in ("num_samples", "max_episodes") or key.startswith("grid_config."):
                value = OmegaConf.select(cfg, key, default=missing)
                expected = OmegaConf.select(settings, key, default=missing)
            else:
                continue
            if value is missing or expected is missing or value != expected:
                raise ValueError(
                    f"override {override.input_line!r} conflicts with fixed evaluation set"
                )


def validate_movingai_overrides(cfg, hydra_cfg, suite_name):
    """Reject explicit generated-population controls for the fixed suite."""
    overrides = OverridesParser.create().parse_overrides(
        hydra_cfg.get("overrides", {}).get("task", [])
    )
    rejected = (
        "grid_config", "num_samples", "max_episodes",
        "fixed_eval_start", "fixed_eval_stop",
    )
    for override in overrides:
        key = override.key_or_group
        if any(key == name or key.startswith(f"{name}.") for name in rejected):
            raise ValueError(
                f"override {override.input_line!r} is invalid for {suite_name}; "
                "use evaluation_suite fields"
            )


def evaluate_instance(
    planner,
    grid_config_generator,
    *,
    instance_seed: int,
    index: int,
    model_name: str,
    grid_config_name: str,
    max_episodes: int,
    animation: bool,
    requested_num_agents: int | None = None,
) -> tuple[dict, object]:
    grid_config = (
        grid_config_generator(instance_seed)
        if requested_num_agents is None
        else grid_config_generator(
            instance_seed,
            num_agents=requested_num_agents,
        )
    )
    if grid_config is None:
        raise RuntimeError(
            "could not generate grid config for "
            f"seed {instance_seed} with num_agents={requested_num_agents}"
        )

    row, env = evaluate_grid_config_instance(
        planner,
        grid_config,
        index=index,
        model_name=model_name,
        evaluation_name=grid_config_name,
        max_episodes=max_episodes,
        animation=animation,
    )
    actual_num_agents = row["num_agents"]
    if requested_num_agents is not None and actual_num_agents != requested_num_agents:
        raise RuntimeError(
            f"generated {actual_num_agents} agents, requested {requested_num_agents}"
        )
    row_items = list(row.items())
    # Preserve the established generated-map CSV column order.
    row_items.insert(4, ("instance_seed", instance_seed))
    return dict(row_items), env


def evaluate_grid_config_instance(
    planner,
    grid_config,
    *,
    index: int,
    model_name: str,
    evaluation_name: str,
    max_episodes: int,
    animation: bool,
    metadata=None,
) -> tuple[dict, object]:
    if isinstance(planner, RouterUsagePlanner):
        planner.begin_instance(index)
    native = planner.planner if isinstance(planner, RouterUsagePlanner) else planner
    timing = getattr(native, "inference_timing", None)
    if timing is not None:
        timing.begin_instance(index)
    metrics = RolloutMetrics()
    started_at = time.perf_counter()
    env, _, _, _ = run_planner(
        planner,
        grid_config,
        max_episodes=max_episodes,
        animation=animation,
        metrics=metrics,
        record_history=False,
    )
    elapsed = time.perf_counter() - started_at
    observations = metrics.initial_observations
    row = {
        "model": model_name,
        "map": evaluation_name,
        "num_agents": len(observations),
        "index": index,
        "instance_id": instance_id_from_observations(observations),
        "elapsed_sec": elapsed,
        **metrics.solution_quality(),
        **metrics.pogema_solution_quality(horizon=max_episodes),
    }
    if metadata:
        row.update(metadata)
    if timing is not None:
        row.update(timing.summary())
    return row, env


@hydra.main(version_base=None, config_path="conf", config_name="eval_model")
def main(cfg):
    with ExitStack() as resources:
        return _evaluate(cfg, resources)


def _evaluate(cfg, resources):
    hydra_cfg = hydra.core.hydra_config.HydraConfig.get()
    log_dir = Path(hydra_cfg["runtime"]["output_dir"])
    grid_config_name = selected_evaluation_name(hydra_cfg["runtime"]["choices"])
    fixed_set = None
    movingai_suite = None
    if cfg.get("fixed_eval_set_dir") is not None:
        if cfg.evaluation_suite is not None:
            raise ValueError("fixed_eval_set_dir and evaluation_suite are mutually exclusive")
        fixed_root = Path(cfg.fixed_eval_set_dir).resolve()
        if log_dir.resolve().is_relative_to(fixed_root):
            raise ValueError("fixed evaluation output must be outside the source set")
        fixed_set = load_fixed_eval_set(fixed_root)
        validate_fixed_overrides(cfg, hydra_cfg, fixed_set)
        grid_config_name = fixed_set.settings["grid_config_name"]
        start = cfg.get("fixed_eval_start")
        stop = cfg.get("fixed_eval_stop")
        if (start is None) != (stop is None):
            raise ValueError("fixed_eval_start and fixed_eval_stop must be set together")
        if start is None:
            start, stop = 0, len(fixed_set.instances)
        if not (type(start) is int and type(stop) is int
                and 0 <= start < stop <= len(fixed_set.instances)):
            raise ValueError("invalid fixed evaluation range")
    elif grid_config_name == "movingai_random512":
        validate_movingai_overrides(cfg, hydra_cfg, grid_config_name)
        suite_cfg = OmegaConf.to_container(cfg.evaluation_suite, resolve=True)
        suite_cfg.pop("_target_")
        movingai_suite = MovingAIRandom512EvaluationSuite(**suite_cfg)
        if log_dir.resolve().is_relative_to(movingai_suite.root):
            raise ValueError("MovingAI evaluation output must be outside the source set")
    elif cfg.get("fixed_eval_start") is not None or cfg.get("fixed_eval_stop") is not None:
        raise ValueError("fixed_eval_start/stop require fixed_eval_set_dir")
    set_global_seeds(cfg.seed)
    if cfg.save_animation:
        (log_dir / "animation").mkdir(parents=True, exist_ok=True)

    planner_metadata = OmegaConf.to_container(cfg.planner, resolve=True)
    planner_cfg = dict(planner_metadata)
    model_name = planner_base_name(planner_cfg)
    planner_cfg.pop("name", None)
    logger.info(
        f"evaluate '{model_name}' ({planner_cfg.get('type')}) on {grid_config_name}"
    )
    planner = build_planner(planner_cfg)
    inference_timing = None
    if cfg.get("record_inference_timing", False):
        if not isinstance(planner, NeuralPlanner):
            raise ValueError("record_inference_timing requires a native MAGAT/ReCAT/MoE planner")
        stream = resources.enter_context(
            (log_dir / "inference_timing.csv").open("w", newline="", encoding="utf-8")
        )
        inference_timing = InferenceTiming(stream, device=planner.device)
        planner.inference_timing = inference_timing
    if cfg.get("record_router_usage", False):
        planner = resources.enter_context(
            record_router_usage(planner, log_dir / "router_usage.csv")
        )
    results = []
    if fixed_set is not None:
        planner_radius = getattr(planner, "obs_radius", None)
        if planner_radius is not None and any(
            instance.scenario.grid_config.obs_radius != planner_radius
            for instance in fixed_set.instances
        ):
            raise ValueError("planner obs_radius is incompatible with fixed evaluation set")
        for i in tqdm(range(start, stop), desc="eval"):
            instance = fixed_set.instances[i]
            row, env = evaluate_grid_config_instance(
                planner=planner,
                grid_config=instance.scenario.grid_config,
                index=i,
                model_name=model_name,
                evaluation_name=grid_config_name,
                max_episodes=instance.scenario.grid_config.max_episode_steps,
                animation=cfg.save_animation,
            )
            if row["instance_id"] != instance.scenario.instance_id:
                raise ValueError("fixed evaluation scenario identity changed during rollout")
            row.update(
                fixed_eval_set_id=fixed_set.set_id,
                instance_seed=instance.candidate_seed,
            )
            results.append(row)
            if cfg.save_animation:
                env.save_animation(log_dir / f"animation/{i:06d}.svg")
    elif movingai_suite is not None:
        planner_radius = getattr(planner, "obs_radius", None)
        if planner_radius is not None and planner_radius != movingai_suite.obs_radius:
            raise ValueError("planner obs_radius is incompatible with MovingAI evaluation suite")
        for instance in tqdm(
            movingai_suite.generate(), total=len(movingai_suite), desc="eval"
        ):
            metadata = {
                "evaluation_suite": grid_config_name,
                "suite_mode": str(cfg.evaluation_suite.mode),
                "set_id": movingai_suite.set_id,
                "benchmark_instance_id": instance.benchmark_instance_id,
                "map_name": instance.map_name,
                "scenario_name": instance.scenario_name,
                "scenario_index": instance.scenario_index,
                "max_episodes": movingai_suite.max_episodes,
                "policy_seed": cfg.seed,
            }
            try:
                row, env = evaluate_grid_config_instance(
                    planner=planner,
                    grid_config=instance.grid_config,
                    index=instance.index,
                    model_name=model_name,
                    evaluation_name=grid_config_name,
                    max_episodes=movingai_suite.max_episodes,
                    animation=cfg.save_animation,
                    metadata=metadata,
                )
                if row["num_agents"] != instance.num_agents:
                    raise RuntimeError(
                        f"MovingAI agent count changed at index={instance.index}"
                    )
            except Exception as error:
                raise RuntimeError(
                    f"MovingAI map={instance.map_name} "
                    f"scenario={instance.scenario_name} "
                    f"scenario_index={instance.scenario_index} "
                    f"index={instance.index} num_agents={instance.num_agents}"
                ) from error
            results.append(row)
            if cfg.save_animation:
                env.save_animation(log_dir / f"animation/{instance.index:06d}.svg")
    elif cfg.evaluation_suite is not None:
        raise ValueError("only movingai_random512 evaluation_suite is supported")
    else:
        grid_config_generator = instantiate(cfg.grid_config)
        grid_config_dict = OmegaConf.to_container(cfg.grid_config, resolve=True)
        candidates = grid_config_dict.get("cands_num_agents")
        agent_schedule = build_num_agents_eval_schedule(
            int(cfg.num_samples),
            candidates,
        )
        if candidates:
            logger.info(
                "target eval samples by num_agents={}",
                build_num_agents_targets(int(cfg.num_samples), candidates),
            )

        rng = np.random.default_rng(cfg.seed)
        for i in tqdm(range(cfg.num_samples), desc="eval"):
            instance_seed = int(rng.integers(np.iinfo(np.int64).max))
            requested_num_agents = agent_schedule[i]
            row, env = evaluate_instance(
                planner,
                grid_config_generator,
                instance_seed=instance_seed,
                index=i,
                model_name=model_name,
                grid_config_name=grid_config_name,
                requested_num_agents=requested_num_agents,
                max_episodes=cfg.max_episodes,
                animation=cfg.save_animation,
            )
            results.append(row)
            if cfg.save_animation:
                env.save_animation(log_dir / f"animation/{i:06d}.svg")

    df = pd.DataFrame(results)
    df.to_csv(log_dir / "results.csv", index=False)
    if cfg.evaluation_suite is not None:
        summarize_official(df, ("num_agents",)).to_csv(
            log_dir / "summary_by_agents.csv", index=False
        )
        summarize_official(df, ("map_name", "num_agents")).to_csv(
            log_dir / "summary_by_map.csv", index=False
        )

    solved = df.query("solved")
    stats = {
        "model": model_name,
        "map": grid_config_name,
        "num_samples": len(results),
        "success_rate": float(df["solved"].mean()),
        "mean_goal_fraction": float(df["goal_fraction"].mean()),
        "mean_SoC": float(df["SoC"].mean()),
        "mean_normalized_SoC": float(df["normalized_SoC"].mean()),
        "sum_of_costs_subopt": (
            float(solved["sum_of_costs_subopt"].mean()) if len(solved) else None
        ),
        "makespan_subopt": (
            float(solved["makespan_subopt"].mean()) if len(solved) else None
        ),
        "elapsed_sec": float(solved["elapsed_sec"].mean()) if len(solved) else None,
    }
    if fixed_set is not None:
        stats["fixed_eval_set_id"] = fixed_set.set_id
    if inference_timing is not None:
        stats["inference_timing"] = inference_timing.summary(overall=True)
    if movingai_suite is not None:
        stats.update(
            set_id=movingai_suite.set_id,
            start=movingai_suite.start,
            stop=movingai_suite.stop,
            max_episodes=movingai_suite.max_episodes,
            policy_seed=int(cfg.seed),
            planner=planner_metadata,
        )
    if cfg.evaluation_suite is not None:
        stats.update(
            CSR=float(df["CSR"].mean()),
            SoC=float(df["SoC"].mean()),
            official_makespan=float(df["official_makespan"].mean()),
        )
    with open(log_dir / "stats.yaml", "w") as f:
        yaml.safe_dump(stats, f)
    logger.info("stats:")
    for k, v in stats.items():
        logger.info(f"  {k}\t{v}")
    logger.info(f"save results in {log_dir}")


if __name__ == "__main__":
    main()
