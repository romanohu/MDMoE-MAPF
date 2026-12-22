"""Canonical MAPF instance identity and instance-disjoint split helpers."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Iterable, Mapping

import numpy as np

from moe_mapf.planners.grid_utils import read_global_mapf_state


def instance_id(obstacles, positions, targets) -> str:
    """Hash an unpadded map and its paired start-goal assignments."""
    obstacle_array = np.asarray(obstacles)
    position_array = np.asarray(positions)
    target_array = np.asarray(targets)
    if obstacle_array.ndim != 2:
        raise ValueError("obstacles must be a 2D array")
    if position_array.ndim != 2 or position_array.shape[1:] != (2,):
        raise ValueError("positions must have shape [N, 2]")
    if target_array.shape != position_array.shape:
        raise ValueError("targets must match positions shape")

    pairs = sorted(
        (
            [int(start[0]), int(start[1])],
            [int(goal[0]), int(goal[1])],
        )
        for start, goal in zip(position_array, target_array)
    )
    payload = {
        "obstacles": {
            "shape": list(obstacle_array.shape),
            "cells": obstacle_array.astype(np.int64).tolist(),
        },
        "start_goal_pairs": pairs,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def instance_id_from_observations(observations, obs_radius: int) -> str:
    """Recover and hash the unpadded initial state in MAPF observations."""
    obstacles, positions, targets = read_global_mapf_state(observations)
    if isinstance(obs_radius, bool) or not isinstance(obs_radius, int) or obs_radius < 0:
        raise ValueError("obs_radius must be a non-negative integer")
    if obs_radius:
        if min(obstacles.shape) <= 2 * obs_radius:
            raise ValueError("global_obstacles is too small for observation padding")
        obstacles = obstacles[obs_radius:-obs_radius, obs_radius:-obs_radius]
    return instance_id(obstacles, positions - obs_radius, targets - obs_radius)


def make_assignments(
    instance_ids: Iterable[str], *, seed: int = 42, val_fraction: float = 0.2
) -> dict[str, str]:
    """Assign unique instance identities deterministically to train or validation."""
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    unique = sorted(set(instance_ids))
    random.Random(seed).shuffle(unique)
    num_val = math.floor(len(unique) * val_fraction)
    if not 0 < num_val < len(unique):
        raise ValueError("instance split requires nonempty train and validation partitions")
    return {
        key: "val" if index < num_val else "train"
        for index, key in enumerate(unique)
    }


def make_split_metadata(
    instance_counts: Mapping[str, int],
    *,
    seed: int = 42,
    val_fraction: float = 0.2,
    inherited: Mapping | None = None,
) -> dict:
    """Build split metadata, recounting the configurations actually represented."""
    if inherited is None:
        assignments = make_assignments(
            instance_counts, seed=seed, val_fraction=val_fraction
        )
    else:
        source_assignments = inherited["assignments"]
        missing = sorted(set(instance_counts) - set(source_assignments))
        if missing:
            raise ValueError(
                f"missing assignment for {missing}; old data requires raw reconversion"
            )
        assignments = {key: source_assignments[key] for key in instance_counts}
        seed = inherited["seed"]
        val_fraction = inherited["val_fraction"]

    num_instances = {"train": 0, "val": 0}
    num_configurations = {"train": 0, "val": 0}
    for key, count in instance_counts.items():
        partition = assignments[key]
        if partition not in num_instances:
            raise ValueError(f"invalid assignment for {key}: {partition!r}")
        num_instances[partition] += 1
        num_configurations[partition] += int(count)
    return {
        "seed": seed,
        "val_fraction": val_fraction,
        "assignments": assignments,
        "num_instances": num_instances,
        "num_configurations": num_configurations,
    }


def partition_samples(samples, assignments) -> tuple[list, list]:
    """Partition graphs by their originating instance identity."""
    train = []
    val = []
    for sample in samples:
        parent_id = getattr(sample, "parent_instance_id", None)
        if not parent_id:
            raise ValueError(
                "sample lacks parent_instance_id; old data requires raw reconversion"
            )
        if parent_id not in assignments:
            raise ValueError(
                f"unknown parent_instance_id {parent_id!r}; raw reconversion is required"
            )
        partition = assignments[parent_id]
        if partition == "train":
            train.append(sample)
        elif partition == "val":
            val.append(sample)
        else:
            raise ValueError(f"invalid assignment for {parent_id}: {partition!r}")
    return train, val
