from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def build_num_agents_targets(
    num_samples: int,
    cands_num_agents: Sequence[int] | None,
) -> dict[int, int]:
    candidates = [int(value) for value in (cands_num_agents or ())]
    if num_samples < 0:
        raise ValueError("num_samples must be non-negative")
    if any(value <= 0 for value in candidates):
        raise ValueError("cands_num_agents must contain positive integers")
    if len(set(candidates)) != len(candidates):
        raise ValueError("cands_num_agents must not contain duplicates")
    if not candidates:
        return {}
    base, remainder = divmod(int(num_samples), len(candidates))
    return {
        num_agents: base + (1 if index < remainder else 0)
        for index, num_agents in enumerate(candidates)
    }


def build_num_agents_eval_schedule(
    num_samples: int,
    cands_num_agents: Sequence[int] | None,
) -> list[int | None]:
    candidates = [int(value) for value in (cands_num_agents or ())]
    targets = build_num_agents_targets(num_samples, candidates)
    if not candidates:
        return [None] * int(num_samples)

    used = {num_agents: 0 for num_agents in candidates}
    schedule: list[int | None] = []
    while len(schedule) < int(num_samples):
        pending = [
            (index, num_agents)
            for index, num_agents in enumerate(candidates)
            if used[num_agents] < targets[num_agents]
        ]
        _, selected = min(
            pending,
            key=lambda item: (
                used[item[1]] / targets[item[1]],
                used[item[1]],
                item[0],
            ),
        )
        used[selected] += 1
        schedule.append(selected)
    return schedule


def planner_base_name(
    planner: Mapping[str, Any],
    *,
    overrides: Sequence[str] | None = None,
) -> str:
    """Return an explicit planner label or a useful architecture fallback."""
    planner_type = _nonempty_string(planner.get("type"))
    name = _nonempty_string(planner.get("name"))
    old_default_neural_name = (
        planner_type == "neural"
        and name == "distill"
        and overrides is not None
        and not _contains_override(overrides, "planner.name")
    )
    model_type = _nonempty_string(planner.get("model_type"))
    if name is not None and not old_default_neural_name:
        base_name = name
    elif planner_type == "neural" and model_type is not None:
        base_name = model_type
    else:
        base_name = name or planner_type or "unknown"

    shielding = _nonempty_string(planner.get("collision_shielding"))
    if shielding == "pibt" and not base_name.endswith("+pibt"):
        return f"{base_name}+pibt"
    return base_name


def selected_grid_config_name(runtime_choices: Mapping[str, Any]) -> str:
    value = runtime_choices.get("grid_config")
    if value is None or not str(value).strip():
        raise ValueError("Hydra runtime choices do not contain grid_config")
    return str(value).strip()


def selected_evaluation_name(runtime_choices: Mapping[str, Any]) -> str:
    suite = _nonempty_string(runtime_choices.get("evaluation_suite"))
    if suite is not None:
        return suite
    return selected_grid_config_name(runtime_choices)


def instance_id_from_observations(
    observations: Sequence[Mapping[str, Any]],
) -> str:
    if not observations:
        raise ValueError("cannot identify an instance without observations")
    obstacles = np.asarray(observations[0]["global_obstacles"], dtype=np.int8)
    starts = [
        [int(value) for value in observation["global_xy"]]
        for observation in observations
    ]
    targets = [
        [int(value) for value in observation["global_target_xy"]]
        for observation in observations
    ]
    payload = {
        "obstacles": obstacles.astype(int).tolist(),
        "starts": starts,
        "targets": targets,
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _contains_override(overrides: Sequence[str], key: str) -> bool:
    return any(override.split("=", 1)[0].lstrip("+~") == key for override in overrides)


def _nonempty_string(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None
