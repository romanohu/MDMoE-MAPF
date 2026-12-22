"""Exact fixed MAPF scenarios and independently validated solution metrics."""

from dataclasses import dataclass
from copy import deepcopy
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING

import numpy as np
from pogema import GridConfig, pogema_v0

from moe_mapf.eval_results import build_num_agents_eval_schedule, instance_id_from_observations
from moe_mapf.expert_instances import grid_config_from_observations
from moe_mapf.planners.grid_utils import (
    _integer_coordinate,
    _obstacle_array,
    _validate_free_coordinates,
)

if TYPE_CHECKING:
    from moe_mapf.interfaces.lacam3.first_feasible import SolveOutcome


@dataclass(frozen=True)
class FixedScenario:
    instance_id: str
    grid_config: GridConfig


@dataclass(frozen=True)
class FixedEvalInstance:
    scenario: FixedScenario
    candidate_seed: int
    lacam_metrics: dict


@dataclass(frozen=True)
class FixedEvaluationSet:
    set_id: str
    settings: dict
    instances: list[FixedEvalInstance]


def _geometry(config: GridConfig):
    obstacles = _obstacle_array(config.map)
    coordinates = []
    for name, values in (("starts", config.agents_xy), ("goals", config.targets_xy)):
        if values is None or len(values) != config.num_agents or not len(values):
            raise ValueError(f"{name} must contain one coordinate per agent")
        points = np.asarray([_integer_coordinate(value, name) for value in values])
        _validate_free_coordinates(obstacles, points, name)
        if len(set(map(tuple, points))) != len(points):
            raise ValueError(f"{name} must be unique")
        coordinates.append(points)
    return obstacles, *coordinates


def _reset_observations(config: GridConfig):
    env = pogema_v0(config)
    try:
        observations, _ = env.reset()
        return observations
    finally:
        env.close()


def realize_scenario(template: GridConfig, *, horizon: int) -> FixedScenario:
    """Freeze a single reset, preserving its padded-observation identity."""
    if template.on_target == "restart":
        raise ValueError("changing-goal / lifelong tasks are not fixed scenarios")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
        raise ValueError("horizon must be a positive integer")
    template = template.model_copy(update={"observation_type": "MAPF"})
    if template.targets_xy is not None:
        goals = [_integer_coordinate(value, "goals") for value in template.targets_xy]
        if len(set(map(tuple, goals))) != len(goals):
            raise ValueError("goals must be unique")
    observations = _reset_observations(template)
    instance_id = instance_id_from_observations(observations)
    explicit = grid_config_from_observations(observations, template, horizon)
    _geometry(explicit)
    if instance_id_from_observations(_reset_observations(explicit)) != instance_id:
        raise ValueError("explicit configuration does not reproduce the instance")
    return FixedScenario(instance_id, explicit)


def encode_scenario(scenario: FixedScenario) -> tuple[str, str]:
    """Encode unpadded row/column geometry in MovingAI map/scen format."""
    obstacles, starts, goals = _geometry(scenario.grid_config)
    height, width = obstacles.shape
    map_text = f"type octile\nheight {height}\nwidth {width}\nmap\n"
    map_text += "".join(
        "".join("@" if cell else "." for cell in row) + "\n" for row in obstacles
    )
    scene_text = "version 1\n"
    for agent, ((sr, sc), (gr, gc)) in enumerate(zip(starts, goals)):
        scene_text += (
            f"{agent}\t{scenario.instance_id}.map\t{width}\t{height}\t"
            f"{sc}\t{sr}\t{gc}\t{gr}\t0\n"
        )
    return map_text, scene_text


def decode_scenario(map_text: str, scene_text: str, environment: dict) -> FixedScenario:
    """Restore artifact geometry; environment supplies only non-placement settings."""
    lines = map_text.splitlines()
    if len(lines) < 5 or lines[0] != "type octile" or lines[3] != "map":
        raise ValueError("invalid MovingAI map header")
    if not lines[1].startswith("height ") or not lines[2].startswith("width "):
        raise ValueError("invalid map dimensions")
    height, width = int(lines[1][7:]), int(lines[2][6:])
    rows = lines[4:]
    if height <= 0 or width <= 0 or len(rows) != height or any(
        len(row) != width or set(row) - {".", "@"} for row in rows
    ):
        raise ValueError("map cells do not match dimensions or alphabet")
    obstacles = [[int(cell == "@") for cell in row] for row in rows]
    lines = scene_text.splitlines()
    if len(lines) < 2 or lines[0] != "version 1":
        raise ValueError("invalid or empty MovingAI scenario")
    starts, goals = [], []
    map_name = None
    for agent, line in enumerate(lines[1:]):
        fields = line.split("\t")
        if len(fields) != 9:
            raise ValueError("scenario rows must have nine fields")
        if fields[0] != str(agent) or int(fields[2]) != width or int(fields[3]) != height:
            raise ValueError("scenario index or dimensions do not match map")
        if map_name is None:
            map_name = fields[1]
        elif fields[1] != map_name:
            raise ValueError("scenario map names must match")
        starts.append([int(fields[5]), int(fields[4])])
        goals.append([int(fields[7]), int(fields[6])])
    for name, points in (("starts", starts), ("goals", goals)):
        _validate_free_coordinates(np.asarray(obstacles), points, name)
        if len(set(map(tuple, points))) != len(points):
            raise ValueError(f"{name} must be unique")
    placement = {
        "map", "map_name", "width", "height", "size", "num_agents",
        "agents_xy", "targets_xy", "possible_agents_xy", "possible_targets_xy",
    }
    payload = {key: value for key, value in environment.items() if key not in placement}
    if payload.get("integration") is None:
        payload.pop("integration", None)
    payload.update(
        map=obstacles, width=width, height=height, size=max(width, height),
        agents_xy=starts, targets_xy=goals, num_agents=len(starts),
    )
    config = GridConfig(**payload)
    _geometry(config)
    scenario = realize_scenario(config, horizon=config.max_episode_steps)
    if map_name != f"{scenario.instance_id}.map":
        raise ValueError("scenario filename does not match its instance identity")
    return scenario


def validate_solution(scenario: FixedScenario, path: list) -> dict[str, int]:
    """Check a complete time-major path, including its final configuration."""
    obstacles, starts, goals = _geometry(scenario.grid_config)
    positions = np.asarray(path)
    if positions.ndim != 3 or positions.shape[1:] != (len(starts), 2) or not len(positions):
        raise ValueError("path must have nonempty shape [T, N, 2]")
    positions = np.asarray([
        [_integer_coordinate(point, "path") for point in frame] for frame in positions
    ])
    for frame in positions:
        _validate_free_coordinates(obstacles, frame, "path")
        if len(set(map(tuple, frame))) != len(starts):
            raise ValueError("path has a vertex collision")
    if not np.array_equal(positions[0], starts) or not np.array_equal(positions[-1], goals):
        raise ValueError("path must begin at starts and end at goals")
    if np.any(np.abs(np.diff(positions, axis=0)).sum(axis=-1) > 1):
        raise ValueError("path moves must be cardinal steps or waits")
    for previous, current in zip(positions, positions[1:]):
        previous_owners = {tuple(point): agent for agent, point in enumerate(previous)}
        for agent, point in enumerate(current):
            other = previous_owners.get(tuple(point))
            if (
                other is not None and other != agent
                and np.array_equal(current[other], previous[agent])
            ):
                raise ValueError("path has an edge swap")
    arrival_times = []
    for agent, goal in enumerate(goals):
        away = np.flatnonzero(np.any(positions[:, agent] != goal, axis=-1))
        arrival_times.append(int(away[-1] + 1) if len(away) else 0)
    return {"makespan": len(positions) - 1, "sum_of_costs": sum(arrival_times)}


def _canonical_json(payload) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def atomic_write_json(path: Path, payload: dict) -> None:
    _atomic_write_text(path, _canonical_json(payload) + "\n")


def fixed_eval_schedule(settings: dict) -> list[int | None]:
    """Validate population settings before drawing seeds or reading artifacts."""
    if not isinstance(settings, dict):
        raise ValueError("fixed-set settings must be an object")
    for name in ("num_samples", "max_episodes"):
        value = settings.get(name)
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if type(settings.get("seed")) is not int or settings["seed"] < 0:
        raise ValueError("seed must be a non-negative integer")
    if type(settings.get("solver_seed")) is not int or not -(2**31) <= settings["solver_seed"] < 2**31:
        raise ValueError("solver_seed must fit a native signed 32-bit integer")
    # Legacy accepted sets predate bounded construction; they remain readable.
    time_limit = settings.get("solver_time_limit", 60.0)
    if isinstance(time_limit, bool) or not isinstance(time_limit, (float, int)) or not (
        math.isfinite(time_limit) and time_limit > 0
    ):
        raise ValueError("solver_time_limit must be finite and positive")
    if not isinstance(settings.get("grid_config"), dict) or not isinstance(
        settings.get("grid_config_name"), str
    ):
        raise ValueError("resolved grid_config and grid_config_name are required")
    _canonical_json(settings)
    return build_num_agents_eval_schedule(
        settings["num_samples"], settings["grid_config"].get("cands_num_agents"),
    )


def _artifact_path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise ValueError("artifact path must be a nonempty relative path")
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("artifact path escapes the set root")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()) or resolved == root.resolve():
        raise ValueError("artifact path escapes the set root")
    return resolved


def _write_artifact(root: Path, relative: str, text: str) -> dict:
    path = _artifact_path(root, relative)
    _atomic_write_text(path, text)
    return {"path": relative, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _read_artifact(root: Path, artifact: dict) -> str:
    path = _artifact_path(root, artifact["path"])
    try:
        data = path.read_bytes()
    except OSError as error:
        raise ValueError(f"missing or unreadable artifact: {artifact['path']}") from error
    if hashlib.sha256(data).hexdigest() != artifact["sha256"]:
        raise ValueError(f"artifact checksum mismatch: {artifact['path']}")
    return data.decode("utf-8")


def save_scenario_artifacts(root: Path, scenario: FixedScenario, *, prefix: str) -> dict:
    """Persist exact input before search; pending references survive interruption."""
    map_text, scene_text = encode_scenario(scenario)
    placement = {
        "map", "map_name", "width", "height", "size", "num_agents", "agents_xy",
        "targets_xy", "possible_agents_xy", "possible_targets_xy",
    }
    environment = {
        key: value for key, value in scenario.grid_config.model_dump(mode="json").items()
        if key not in placement
    }
    return {
        "instance_id": scenario.instance_id,
        "num_agents": scenario.grid_config.num_agents,
        "environment": environment,
        "artifacts": {
            "map": _write_artifact(root, f"{prefix}.map", map_text),
            "scenario": _write_artifact(root, f"{prefix}.scen", scene_text),
        },
    }


def read_scenario_artifacts(root: Path, entry: dict) -> FixedScenario:
    scenario = decode_scenario(
        _read_artifact(root, entry["artifacts"]["map"]),
        _read_artifact(root, entry["artifacts"]["scenario"]), entry["environment"],
    )
    if scenario.instance_id != entry["instance_id"]:
        raise ValueError("artifact instance identity mismatch")
    if scenario.grid_config.num_agents != entry["num_agents"]:
        raise ValueError("artifact agent count mismatch")
    return scenario


def validate_elapsed(elapsed_sec) -> None:
    if isinstance(elapsed_sec, bool) or not isinstance(elapsed_sec, (float, int)) or not (
        math.isfinite(elapsed_sec) and elapsed_sec >= 0
    ):
        raise ValueError("solver elapsed_sec must be finite and non-negative")


def save_fixed_instance(root: Path, scenario: FixedScenario, *, candidate_seed: int,
                        outcome: "SolveOutcome") -> dict:
    if outcome.status != "solved":
        raise ValueError("only solved instances can be saved")
    metrics = validate_solution(scenario, outcome.path)
    validate_elapsed(outcome.elapsed_sec)
    if not isinstance(outcome.solver_info, dict):
        raise ValueError("solver provenance must be an object")
    _canonical_json(outcome.solver_info)
    prefix = f"instances/{scenario.instance_id}"
    entry = save_scenario_artifacts(root, scenario, prefix=prefix)
    entry["artifacts"]["solution"] = _write_artifact(
        root, f"{prefix}.solution.json",
        _canonical_json({"schema_version": 1, "positions": outcome.path}) + "\n",
    )
    entry.update(candidate_seed=candidate_seed, path_metrics=metrics,
                 elapsed_sec=outcome.elapsed_sec, solver_info=outcome.solver_info)
    return entry


def fixed_set_id(manifest: dict) -> str:
    settings = deepcopy(manifest["settings"])
    for map_type in settings["grid_config"].get("map_types", []):
        # The source locator is machine-specific; saved artifact checksums bind its content.
        map_type.pop("map_fpaths", None)
    population = {
        "settings": settings,
        "accepted": [
            {"instance_id": entry["instance_id"], "environment": entry["environment"], "checksums": {
                name: artifact["sha256"] for name, artifact in entry["artifacts"].items()
            }} for entry in manifest["accepted"]
        ],
    }
    return hashlib.sha256(_canonical_json(population).encode("utf-8")).hexdigest()


def validate_fixed_manifest(root: Path, manifest: dict, *, require_complete: bool) -> list[FixedEvalInstance]:
    """Validate committed entries for both read-only evaluation and explicit resume."""
    try:
        if type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1:
            raise ValueError("unsupported fixed-set schema version")
        status = manifest["status"]
        if status not in {"building", "complete"} or (require_complete and status != "complete"):
            raise ValueError("fixed evaluation set is incomplete")
        schedule = fixed_eval_schedule(manifest["settings"])
        accepted = manifest["accepted"]
        if not isinstance(accepted, list) or len(accepted) > len(schedule) or (
            status == "complete" and len(accepted) != len(schedule)
        ):
            raise ValueError("accepted count does not match requested sample count")
        rng = np.random.default_rng()
        rng.bit_generator.state = manifest["rng_state"]
        if not isinstance(manifest["attempts"], list):
            raise ValueError("attempts must be a list")
        for attempt in manifest["attempts"]:
            if attempt["outcome"] not in {
                "accepted", "timeout", "exhausted", "solver_error", "duplicate",
                "generation_rejected", "error",
            }:
                raise ValueError("invalid candidate outcome")
            for name in ("candidate_index", "candidate_seed"):
                if type(attempt[name]) is not int or attempt[name] < 0:
                    raise ValueError(f"invalid attempt {name}")
            requested = attempt["requested_num_agents"]
            if requested is not None and (type(requested) is not int or requested <= 0):
                raise ValueError("invalid requested agent count")
            if attempt["outcome"] in {"accepted", "timeout", "exhausted", "solver_error"}:
                if "elapsed_sec" in attempt:
                    validate_elapsed(attempt["elapsed_sec"])
                if "solver_info" in attempt and not isinstance(attempt["solver_info"], dict):
                    raise ValueError("invalid attempt solver provenance")
        seen = set()
        instances = []
        for slot, entry in enumerate(accepted):
            if entry["instance_id"] in seen:
                raise ValueError("duplicate accepted instance ID")
            seen.add(entry["instance_id"])
            if type(entry["candidate_seed"]) is not int or entry["candidate_seed"] < 0:
                raise ValueError("invalid candidate seed")
            scenario = read_scenario_artifacts(root, entry)
            if schedule[slot] is not None and scenario.grid_config.num_agents != schedule[slot]:
                raise ValueError("accepted agent counts do not match slot quotas")
            if scenario.grid_config.max_episode_steps != manifest["settings"]["max_episodes"]:
                raise ValueError("artifact horizon does not match set settings")
            solution = json.loads(_read_artifact(root, entry["artifacts"]["solution"]))
            if set(solution) != {"schema_version", "positions"} or type(
                solution["schema_version"]
            ) is not int or solution["schema_version"] != 1:
                raise ValueError("unsupported solution schema")
            metrics = validate_solution(scenario, solution["positions"])
            if metrics != entry["path_metrics"]:
                raise ValueError("stored path metrics do not match solution")
            validate_elapsed(entry["elapsed_sec"])
            if not isinstance(entry["solver_info"], dict):
                raise ValueError("solver provenance must be an object")
            instances.append(FixedEvalInstance(scenario, entry["candidate_seed"], {
                **metrics, "elapsed_sec": entry["elapsed_sec"], "solver_info": entry["solver_info"],
            }))
        pending = manifest["pending"]
        if pending is not None:
            if status == "complete" or len(accepted) == len(schedule):
                raise ValueError("complete set cannot have a pending candidate")
            if pending["slot"] != len(accepted) or pending["requested_num_agents"] != schedule[len(accepted)]:
                raise ValueError("pending candidate does not match the active slot")
            if type(pending["candidate_seed"]) is not int or pending["candidate_seed"] < 0:
                raise ValueError("invalid pending seed")
            if type(pending["candidate_index"]) is not int or pending["candidate_index"] < 0:
                raise ValueError("invalid pending index")
            if pending.get("artifacts"):
                scenario = read_scenario_artifacts(root, pending)
                if pending["requested_num_agents"] is not None and scenario.grid_config.num_agents != pending["requested_num_agents"]:
                    raise ValueError("pending agent count does not match quota")
                if scenario.grid_config.max_episode_steps != manifest["settings"]["max_episodes"]:
                    raise ValueError("pending horizon does not match set settings")
        if status == "complete" and manifest["set_id"] != fixed_set_id(manifest):
            raise ValueError("fixed evaluation set identity mismatch")
        return instances
    except (KeyError, TypeError, OSError, OverflowError) as error:
        raise ValueError("malformed fixed evaluation manifest") from error


def export_lacam_results(root: Path, manifest: dict) -> None:
    fields = ["instance_id", "candidate_seed", "num_agents", "makespan", "sum_of_costs",
              "elapsed_sec", "solver_info", "map_path", "scenario_path", "solution_path"]
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for entry in manifest["accepted"]:
        writer.writerow({
            "instance_id": entry["instance_id"], "candidate_seed": entry["candidate_seed"],
            "num_agents": entry["num_agents"], **entry["path_metrics"],
            "elapsed_sec": entry["elapsed_sec"], "solver_info": _canonical_json(entry["solver_info"]),
            **{f"{name}_path": artifact["path"] for name, artifact in entry["artifacts"].items()},
        })
    _atomic_write_text(root / "lacam_results.csv", output.getvalue())

    attempt_fields = [
        "candidate_index", "candidate_seed", "requested_num_agents", "outcome",
        "instance_id", "num_agents", "elapsed_sec", "makespan", "sum_of_costs",
        "solver_info", "map_path", "scenario_path", "error",
    ]
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=attempt_fields)
    writer.writeheader()
    for attempt in manifest["attempts"]:
        row = {name: attempt.get(name) for name in attempt_fields}
        row["solver_info"] = (_canonical_json(row["solver_info"])
                              if isinstance(row["solver_info"], dict) else "")
        writer.writerow(row)
    _atomic_write_text(root / "lacam_attempts.csv", output.getvalue())

    solver_attempts = [attempt for attempt in manifest["attempts"]
                       if attempt.get("outcome") in {
                           "accepted", "timeout", "exhausted", "solver_error",
                       }]
    successes = sum(attempt["outcome"] == "accepted" for attempt in solver_attempts)
    elapsed = [attempt["elapsed_sec"] for attempt in solver_attempts
               if "elapsed_sec" in attempt]
    accepted = manifest["accepted"]
    stats = {
        "solver_attempts": len(solver_attempts),
        "solver_successes": successes,
        "solver_timeouts": sum(attempt["outcome"] == "timeout" for attempt in solver_attempts),
        "solver_exhaustions": sum(attempt["outcome"] == "exhausted" for attempt in solver_attempts),
        "solver_errors": sum(attempt["outcome"] == "solver_error" for attempt in solver_attempts),
        "solver_success_rate": successes / len(solver_attempts) if solver_attempts else None,
        "mean_elapsed_sec": sum(elapsed) / len(elapsed) if elapsed else None,
        "accepted_quality": {
            "count": len(accepted),
            "mean_makespan": (sum(entry["path_metrics"]["makespan"] for entry in accepted)
                              / len(accepted) if accepted else None),
            "mean_sum_of_costs": (sum(entry["path_metrics"]["sum_of_costs"] for entry in accepted)
                                  / len(accepted) if accepted else None),
        },
    }
    atomic_write_json(root / "lacam_stats.json", stats)


def load_fixed_eval_set(root: Path) -> FixedEvaluationSet:
    root = Path(root)
    try:
        manifest = json.loads((root / "manifest.json").read_text())
    except (OSError, ValueError) as error:
        raise ValueError("cannot read fixed evaluation manifest") from error
    instances = validate_fixed_manifest(root, manifest, require_complete=True)
    return FixedEvaluationSet(manifest["set_id"], manifest["settings"], instances)
