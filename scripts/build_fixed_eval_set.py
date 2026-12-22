"""Build a fixed population using bounded anytime LaCAM3 search."""

from collections.abc import Callable
from functools import partial
import json
from pathlib import Path

import hydra
from hydra.utils import instantiate
import numpy as np
from omegaconf import OmegaConf

from moe_mapf.eval_results import selected_grid_config_name
from moe_mapf.fixed_evaluation import (
    atomic_write_json,
    encode_scenario,
    export_lacam_results,
    fixed_eval_schedule,
    fixed_set_id,
    read_scenario_artifacts,
    realize_scenario,
    save_fixed_instance,
    save_scenario_artifacts,
    validate_elapsed,
    validate_fixed_manifest,
)
from moe_mapf.hydra_run import register_hydra_run_id_resolver


register_hydra_run_id_resolver()


def build_fixed_eval_set(*, out_dir: Path, settings: dict, generate: Callable,
                         solve: Callable, resume: bool = False) -> dict:
    schedule = fixed_eval_schedule(settings)
    # Detach the persisted settings from mutable caller configuration.
    settings = json.loads(json.dumps(settings, allow_nan=False))
    root = Path(out_dir)
    path = root / "manifest.json"
    rng = np.random.default_rng(settings["seed"])
    if resume:
        try:
            manifest = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            raise ValueError("resume requires an existing manifest") from error
        validate_fixed_manifest(root, manifest, require_complete=False)
        if manifest["settings"] != settings:
            raise ValueError("resume settings do not match the existing manifest")
        rng.bit_generator.state = manifest["rng_state"]
        export_lacam_results(root, manifest)
        if manifest["status"] == "complete":
            return manifest
    else:
        if path.exists() or any(
            item.name in {"instances", "pending", "lacam_results.csv",
                          "lacam_attempts.csv", "lacam_stats.json"}
            or item.suffix in {".map", ".scen"} or item.name.endswith(".solution.json")
            for item in root.rglob("*")
        ):
            raise ValueError("fixed-set artifacts already exist; use explicit resume")
        manifest = {
            "schema_version": 1, "status": "building", "settings": settings,
            "rng_state": rng.bit_generator.state,
            "accepted": [], "attempts": [], "pending": None,
        }
        atomic_write_json(path, manifest)

    while len(manifest["accepted"]) < len(schedule):
        slot = len(manifest["accepted"])
        if manifest["pending"] is None:
            manifest["pending"] = {
                "candidate_index": sum(attempt["outcome"] not in {"error", "solver_error"}
                                       for attempt in manifest["attempts"]),
                "slot": slot, "requested_num_agents": schedule[slot],
                "candidate_seed": int(rng.integers(np.iinfo(np.int64).max)),
            }
            manifest["rng_state"] = rng.bit_generator.state
            atomic_write_json(path, manifest)
        pending = manifest["pending"]
        attempt = {name: pending[name] for name in (
            "candidate_index", "candidate_seed", "requested_num_agents",
        )}
        accepted_entry = None
        solver_started = False
        try:
            if pending.get("artifacts"):
                scenario = read_scenario_artifacts(root, pending)
            else:
                kwargs = {} if schedule[slot] is None else {"num_agents": schedule[slot]}
                template = generate(pending["candidate_seed"], **kwargs)
                scenario = None if template is None else realize_scenario(
                    template, horizon=settings["max_episodes"],
                )
                if scenario is not None:
                    if schedule[slot] is not None and scenario.grid_config.num_agents != schedule[slot]:
                        raise ValueError("generated agent count does not match requested quota")
                    pending.update(save_scenario_artifacts(
                        root, scenario,
                        prefix=f"pending/{pending['candidate_index']}-{pending['candidate_seed']}/{scenario.instance_id}",
                    ))
                    atomic_write_json(path, manifest)
            if scenario is None:
                attempt["outcome"] = "generation_rejected"
            elif scenario.instance_id in {entry["instance_id"] for entry in manifest["accepted"]}:
                attempt["outcome"] = "duplicate"
            else:
                attempt.update(
                    instance_id=scenario.instance_id,
                    num_agents=scenario.grid_config.num_agents,
                    map_path=pending["artifacts"]["map"]["path"],
                    scenario_path=pending["artifacts"]["scenario"]["path"],
                )
                solver_input = encode_scenario(scenario)
                solver_started = True
                outcome = solve(*solver_input, num_agents=scenario.grid_config.num_agents,
                                seed=settings["solver_seed"],
                                time_limit=settings["solver_time_limit"])
                validate_elapsed(outcome.elapsed_sec)
                attempt.update(elapsed_sec=outcome.elapsed_sec, solver_info=outcome.solver_info)
                if outcome.status == "exhausted" and outcome.path is None:
                    attempt["outcome"] = "exhausted"
                elif outcome.status == "timeout" and outcome.path is None:
                    attempt["outcome"] = "timeout"
                elif outcome.status == "solved":
                    accepted_entry = save_fixed_instance(
                        root, scenario, candidate_seed=pending["candidate_seed"], outcome=outcome,
                    )
                    attempt.update(outcome="accepted", **accepted_entry["path_metrics"])
                else:
                    raise ValueError("invalid solver outcome")
        except Exception as error:
            if solver_started and hasattr(error, "elapsed_sec") and hasattr(error, "solver_info"):
                validate_elapsed(error.elapsed_sec)
                if not isinstance(error.solver_info, dict):
                    raise ValueError("solver provenance must be an object") from error
                attempt.update(elapsed_sec=error.elapsed_sec, solver_info=error.solver_info)
            manifest["attempts"].append({
                **attempt, "outcome": "solver_error" if solver_started else "error",
                "error": f"{type(error).__name__}: {error}",
            })
            atomic_write_json(path, manifest)
            export_lacam_results(root, manifest)
            raise
        if accepted_entry is not None:
            manifest["accepted"].append(accepted_entry)
        manifest["attempts"].append(attempt)
        manifest["pending"] = None
        atomic_write_json(path, manifest)
        export_lacam_results(root, manifest)

    manifest["status"] = "complete"
    manifest["set_id"] = fixed_set_id(manifest)
    atomic_write_json(path, manifest)
    export_lacam_results(root, manifest)
    return manifest


@hydra.main(version_base=None, config_path="conf", config_name="build_fixed_eval_set")
def main(cfg):
    from moe_mapf.interfaces.lacam3.first_feasible import solve_anytime
    from moe_mapf.interfaces.lacam3.inference import lib_lacam_path

    runtime = hydra.core.hydra_config.HydraConfig.get()["runtime"]
    settings = {name: cfg[name] for name in (
        "seed", "num_samples", "max_episodes", "solver_seed", "solver_time_limit",
    )}
    settings.update(
        grid_config=OmegaConf.to_container(cfg.grid_config, resolve=True),
        grid_config_name=selected_grid_config_name(runtime["choices"]),
    )
    build_fixed_eval_set(
        out_dir=Path(runtime["output_dir"]), settings=settings,
        generate=instantiate(cfg.grid_config),
        solve=partial(solve_anytime, lib_path=lib_lacam_path), resume=cfg.resume,
    )


if __name__ == "__main__":
    main()
