"""Padded MAGAT+ observation encoding used by the retained HMAGAT adapter."""

from collections import deque

import numpy as np
import torch

from moe_mapf.planners.grid_utils import CARDINAL_MOVES


MAGAT_PLUS_OBS_RADIUS = 5
MAGAT_PLUS_LOCAL_SIZE = 11
MAGAT_PLUS_PADDED_SIZE = 13


def magat_plus_distance_tables(
    obstacles: np.ndarray, targets: np.ndarray
) -> np.ndarray:
    """Return one four-neighbor shortest-path table for each target."""
    tables = np.full(
        (len(targets), *obstacles.shape),
        np.inf,
        dtype=np.float32,
    )
    for agent_index, target in enumerate(targets):
        tables[agent_index] = _four_neighbor_distances(obstacles, tuple(target))
    return tables


def build_magat_plus_node_features(
    observations: list[dict],
    *,
    distance_tables: np.ndarray,
    positions: np.ndarray,
    targets: np.ndarray,
    local_observations: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> torch.Tensor:
    """Return the exact four-channel padded MAGAT+ node features.

    Shared with the HMAGAT planner, which uses the identical observation
    encoding and differs only in how agents are connected.
    """
    if local_observations is None:
        local_observations = _local_observations(observations)

    features = []
    for agent_index, (local_obstacles, local_agents) in enumerate(local_observations):
        obstacles_channel = np.pad(local_obstacles.astype(np.float32), 1)
        agents_channel = np.pad(local_agents.astype(np.float32), 1)
        goal_channel = _project_goal_to_padded_fov(
            positions[agent_index], targets[agent_index]
        )
        cost_channel = _cost_to_go_channel(
            distance_tables[agent_index], positions[agent_index]
        )
        features.append(
            np.stack(
                [obstacles_channel, agents_channel, goal_channel, cost_channel],
                axis=0,
            )
        )
    return torch.from_numpy(np.stack(features).astype(np.float32, copy=False))


def _four_neighbor_distances(
    obstacles: np.ndarray, target: tuple[int, int]
) -> np.ndarray:
    unreachable = np.float32(obstacles.size)
    distances = np.full(obstacles.shape, unreachable, dtype=np.float32)
    distances[obstacles.astype(bool, copy=False)] = np.inf
    target_row, target_col = target
    distances[target_row, target_col] = 0.0
    frontier: deque[tuple[int, int]] = deque([(target_row, target_col)])
    height, width = obstacles.shape

    while frontier:
        row, col = frontier.popleft()
        for row_delta, col_delta in CARDINAL_MOVES:
            next_row, next_col = row + row_delta, col + col_delta
            if (
                0 <= next_row < height
                and 0 <= next_col < width
                and not obstacles[next_row, next_col]
                and distances[next_row, next_col] == unreachable
            ):
                distances[next_row, next_col] = distances[row, col] + 1.0
                frontier.append((next_row, next_col))
    return distances


def _local_observations(
    observations: list[dict],
) -> list[tuple[np.ndarray, np.ndarray]]:
    result = []
    local_shape: tuple[int, int] | None = None
    for observation in observations:
        obstacles = _binary_local_array(observation, "obstacles")
        agents = _binary_local_array(observation, "agents")
        if local_shape is None:
            local_shape = obstacles.shape
        elif obstacles.shape != local_shape or agents.shape != local_shape:
            raise ValueError("all local observations must use the same shape")
        result.append((obstacles, agents))
    return result


def _binary_local_array(observation: dict, field: str) -> np.ndarray:
    if field not in observation:
        raise ValueError(f"{field} is required")
    try:
        value = np.asarray(observation[field])
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} must be a rectangular numeric array") from error
    if value.shape != (MAGAT_PLUS_LOCAL_SIZE, MAGAT_PLUS_LOCAL_SIZE):
        raise ValueError(
            f"{field} must have shape ({MAGAT_PLUS_LOCAL_SIZE}, {MAGAT_PLUS_LOCAL_SIZE})"
        )
    if not (
        np.issubdtype(value.dtype, np.bool_)
        or np.issubdtype(value.dtype, np.integer)
        or np.issubdtype(value.dtype, np.floating)
    ):
        raise ValueError(f"{field} must use a boolean or real numeric dtype")
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{field} values must be finite")
    if not np.all((value == 0) | (value == 1)):
        raise ValueError(f"{field} values must be 0 or 1")
    return value.astype(np.float32, copy=False)


def _project_goal_to_padded_fov(position: np.ndarray, target: np.ndarray) -> np.ndarray:
    goal_channel = np.zeros(
        (MAGAT_PLUS_PADDED_SIZE, MAGAT_PLUS_PADDED_SIZE), dtype=np.float32
    )
    relative_goal = target - position
    center = np.array([6, 6])
    if np.all(np.abs(relative_goal) <= MAGAT_PLUS_OBS_RADIUS):
        projected = center + relative_goal
    else:
        angle = np.arctan2(relative_goal[1], relative_goal[0])
        goal_sign = np.sign(relative_goal)
        distance = goal_channel.shape[0] // 2
        if np.pi / 4 <= angle <= np.pi * 3 / 4 or -np.pi * 3 / 4 <= angle <= -np.pi / 4:
            projected_col = int(distance * (goal_sign[1] + 1))
            projected_row = int(
                center[0]
                + np.round(distance * relative_goal[0] / np.abs(relative_goal[1]))
            )
        else:
            projected_row = int(distance * (goal_sign[0] + 1))
            projected_col = int(
                center[1]
                + np.round(distance * relative_goal[1] / np.abs(relative_goal[0]))
            )
        projected = np.array([projected_row, projected_col])
    goal_channel[tuple(projected)] = 1.0
    return goal_channel


def _cost_to_go_channel(
    distance_table: np.ndarray, position: np.ndarray, *, radius: int = 5
) -> np.ndarray:
    row, col = position
    base = distance_table[row, col]
    values = np.empty((2 * radius + 1, 2 * radius + 1), dtype=np.float32)
    height, width = distance_table.shape
    if not np.isfinite(base):
        values.fill(10.0)
    else:
        fallback = base + 10.0
        for local_row in range(values.shape[0]):
            for local_col in range(values.shape[1]):
                source_row = row + local_row - radius
                source_col = col + local_col - radius
                if (
                    0 <= source_row < height
                    and 0 <= source_col < width
                    and np.isfinite(distance_table[source_row, source_col])
                ):
                    values[local_row, local_col] = distance_table[
                        source_row, source_col
                    ]
                else:
                    values[local_row, local_col] = fallback
        values -= base
    values = np.pad(values, 1)
    values /= 10.0
    return np.clip(values, -1.0, 1.0).astype(np.float32, copy=False)
