"""Observation -> PyG feature conversion.

The node feature follows the MAGAT+ design from the LaGAT paper
("Graph Attention-Guided Search for Dense Multi-Agent Pathfinding", 2510.17382),
which stacks up to four FOV-sized channels for each agent:

    obstacles   binary map of obstacles inside the field of view
    agents      binary map of other agents inside the field of view
    goal        one-hot projection of the goal direction onto the FOV
    cost_to_go  normalised cost-to-go, clipped to [-inf, 1]

The channel set is configurable (`feature_channels`) so that a model always
consumes exactly the channels it was trained on.  Edge features are the 3D
vector (relative x, relative y, Manhattan distance) used by MAGAT+.

This mirrors the conversion flow of the reference LaGAT repository
(``magat_plus/convert_to_imitation_dataset.py``) but keeps the simplified
``(2 * obs_radius + 1)`` field-of-view convention used throughout moe-mapf.
"""

import numpy as np
from numba import njit
import torch
from torch_geometric.data import Data
from scipy.spatial import cKDTree

from moe_mapf.instance_split import instance_id_from_observations

# Canonical channel order for the paper's MAGAT+ observation.
DEFAULT_CHANNELS: tuple[str, ...] = ("obstacles", "agents", "goal", "cost_to_go")
ALL_CHANNELS: tuple[str, ...] = ("obstacles", "agents", "goal", "cost_to_go")


def normalise_channels(feature_channels=None) -> tuple[str, ...]:
    """Validate and canonicalise a requested channel list."""
    if feature_channels is None:
        return DEFAULT_CHANNELS
    channels = tuple(feature_channels)
    unknown = [c for c in channels if c not in ALL_CHANNELS]
    if unknown:
        raise ValueError(f"unknown feature channels {unknown}, valid: {ALL_CHANNELS}")
    if not channels:
        raise ValueError("feature_channels must contain at least one channel")
    return channels


@njit(cache=True)
def _cost_to_go_bfs(obstacles, goal_row, goal_col):
    height, width = obstacles.shape
    cost_to_go = np.full((height, width), np.inf)
    cost_to_go[goal_row, goal_col] = 0.0
    queue = np.empty(height * width, dtype=np.int64)
    queue[0] = goal_row * width + goal_col
    head, tail = 0, 1
    while head < tail:
        cell = queue[head]
        head += 1
        row, col = cell // width, cell % width
        distance = cost_to_go[row, col] + 1.0
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            x, y = row + dr, col + dc
            if (
                0 <= x < height
                and 0 <= y < width
                and not obstacles[x, y]
                and cost_to_go[x, y] == np.inf
            ):
                cost_to_go[x, y] = distance
                queue[tail] = x * width + y
                tail += 1
    return cost_to_go


def get_cost_to_go_matrix(
    global_obstacles: np.ndarray, goal: tuple[int, int]
) -> np.ndarray:
    obstacles = np.asarray(global_obstacles)
    if obstacles.ndim != 2:
        raise ValueError("global_obstacles must be a 2D array")
    if len(goal) != 2 or any(
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer)) for value in goal
    ):
        raise ValueError("goal must contain two integer coordinates")
    row, col = map(int, goal)
    if not (0 <= row < obstacles.shape[0] and 0 <= col < obstacles.shape[1]):
        raise ValueError("goal coordinates must be in bounds")
    # Keep the original zero/nonzero obstacle semantics and one compiled dtype.
    return _cost_to_go_bfs(obstacles != 0, row, col)


def get_cost_to_go_matrices(onestep_observations) -> np.ndarray:
    if not onestep_observations:
        return np.array([])
    shape = np.asarray(onestep_observations[0]["global_obstacles"]).shape
    matrices = np.empty((len(onestep_observations), *shape), dtype=np.float64)
    for index, obs in enumerate(onestep_observations):
        if np.asarray(obs["global_obstacles"]).shape != shape:
            raise ValueError("global_obstacles shapes must match")
        matrices[index] = get_cost_to_go_matrix(
            obs["global_obstacles"], obs["global_target_xy"]
        )
    return matrices


def get_start_goal_distances(observations, cost_to_go_matrices=None) -> np.ndarray:
    """Extract scalar distances, without retaining another batch of full maps."""
    distances = np.empty(len(observations), dtype=np.float64)
    for index, obs in enumerate(observations):
        if cost_to_go_matrices is None:
            distances[index] = get_cost_to_go_matrix(
                obs["global_obstacles"], obs["global_target_xy"]
            )[tuple(obs["global_xy"])]
        else:
            distances[index] = cost_to_go_matrices[index][tuple(obs["global_xy"])]
    return distances


def _obstacle_channel(observation, obs_radius: int) -> np.ndarray:
    return np.asarray(observation["obstacles"], dtype=np.float32)


def _agent_channel(observation, obs_radius: int) -> np.ndarray:
    return np.asarray(observation["agents"], dtype=np.float32)


def _goal_channel(observation, obs_radius: int) -> np.ndarray:
    """One-hot projection of the goal direction onto the FOV.

    If the goal lies inside the FOV, it is marked directly; otherwise it is
    projected onto the FOV boundary along the goal direction, following the
    reference LaGAT conversion.
    """
    fov = obs_radius * 2 + 1
    goal_map = np.zeros((fov, fov), dtype=np.float32)
    centre = obs_radius
    gy, gx = observation["global_target_xy"], observation["global_xy"]
    goal = (gy[0] - gx[0], gy[1] - gx[1])

    if abs(goal[0]) <= obs_radius and abs(goal[1]) <= obs_radius:
        goal_map[centre + goal[0], centre + goal[1]] = 1.0
        return goal_map

    angle = np.arctan2(goal[1], goal[0])
    goal_sign = np.sign(goal)
    if (np.pi / 4 <= angle <= np.pi * 3 / 4) or (-np.pi * 3 / 4 <= angle <= -np.pi / 4):
        gy_fov = int(obs_radius * (goal_sign[1] + 1))
        gx_fov = int(centre + np.round(obs_radius * goal[0] / abs(goal[1])))
    else:
        gx_fov = int(obs_radius * (goal_sign[0] + 1))
        gy_fov = int(centre + np.round(obs_radius * goal[1] / abs(goal[0])))
    gx_fov = int(np.clip(gx_fov, 0, fov - 1))
    gy_fov = int(np.clip(gy_fov, 0, fov - 1))
    goal_map[gx_fov, gy_fov] = 1.0
    return goal_map


def _cost_to_go_channel(observation, obs_radius: int, cost_to_go_matrix) -> np.ndarray:
    fov = obs_radius * 2 + 1
    channel = np.ones((fov, fov), dtype=np.float32)
    g_agent_x, g_agent_y = observation["global_xy"]
    d_norm = cost_to_go_matrix[(g_agent_x, g_agent_y)]
    x_min = max(0, g_agent_x - obs_radius)
    # Slice endpoints are exclusive; use the dimension itself so the final
    # map row/column is retained when it falls inside the field of view.
    x_max = min(cost_to_go_matrix.shape[0], g_agent_x + obs_radius + 1)
    y_min = max(0, g_agent_y - obs_radius)
    y_max = min(cost_to_go_matrix.shape[1], g_agent_y + obs_radius + 1)
    window = np.clip(
        (cost_to_go_matrix[x_min:x_max, y_min:y_max] - d_norm) / (2 * obs_radius),
        None,
        1,
    )
    x_d = obs_radius - (g_agent_x - x_min)
    y_d = obs_radius - (g_agent_y - y_min)
    channel[x_d : x_d + window.shape[0], y_d : y_d + window.shape[1]] = window
    return channel


def get_node_feature_from_observations(
    observations,
    obs_radius: int,
    cost_to_go_matrices: np.ndarray | None,
    feature_channels=DEFAULT_CHANNELS,
) -> np.ndarray:
    channels = normalise_channels(feature_channels)
    node_features = []
    for agent_idx, observation in enumerate(observations):
        built = {}
        if "obstacles" in channels:
            built["obstacles"] = _obstacle_channel(observation, obs_radius)
        if "agents" in channels:
            built["agents"] = _agent_channel(observation, obs_radius)
        if "goal" in channels:
            built["goal"] = _goal_channel(observation, obs_radius)
        if "cost_to_go" in channels:
            if cost_to_go_matrices is None:
                raise ValueError(
                    "cost_to_go_matrices is required when cost_to_go is enabled"
                )
            built["cost_to_go"] = _cost_to_go_channel(
                observation, obs_radius, cost_to_go_matrices[agent_idx]
            )
        node_features.append(np.stack([built[c] for c in channels]))
    return np.stack(node_features).astype(np.float32)


def resolve_communication_radius(
    obs_radius: int,
    communication_radius: float | None,
) -> float:
    value = obs_radius if communication_radius is None else communication_radius
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not np.isfinite(value)
        or value <= 0
    ):
        raise ValueError("communication_radius must be a positive finite number")
    return float(value)


def get_pyg_data_from_observations(
    observations,
    obs_radius: int,
    actions=None,
    cost_to_go_matrices: np.ndarray | None = None,
    feature_channels=DEFAULT_CHANNELS,
    communication_radius: float | None = None,
) -> Data:
    resolved_communication_radius = resolve_communication_radius(
        obs_radius, communication_radius
    )
    channels = normalise_channels(feature_channels)
    if cost_to_go_matrices is None and "cost_to_go" in channels:
        cost_to_go_matrices = get_cost_to_go_matrices(observations)

    node_features = get_node_feature_from_observations(
        observations=observations,
        obs_radius=obs_radius,
        cost_to_go_matrices=cost_to_go_matrices,
        feature_channels=channels,
    )
    node_features = torch.from_numpy(node_features).float()

    # Preserve the old dense mask's directed edges, self-loops, and row order.
    global_xys = np.array([obs["global_xy"] for obs in observations])
    coordinates = global_xys.astype(np.float64)
    pairs = cKDTree(coordinates).query_pairs(
        np.nextafter(resolved_communication_radius, np.inf),
        p=2, eps=0, output_type="ndarray",
    )
    # A conservative query plus the original Euclidean comparison preserves
    # rounded radius boundaries (e.g. sqrt(2)), not just integer radii.
    delta = coordinates[pairs[:, 0]] - coordinates[pairs[:, 1]]
    pairs = pairs[np.sqrt(np.sum(delta * delta, axis=1)) <= resolved_communication_radius]
    agents = np.arange(len(observations))
    pairs = np.concatenate([pairs, pairs[:, ::-1], np.column_stack([agents, agents])])
    pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    edge_index = torch.from_numpy(pairs.T.copy()).long()
    pos_diff = global_xys[pairs[:, 0]] - global_xys[pairs[:, 1]]
    edge_attr_np = np.concatenate(
        [pos_diff, np.abs(pos_diff).sum(axis=1, keepdims=True)], axis=1
    )
    edge_attr = torch.from_numpy(edge_attr_np).float()
    data = Data(x=node_features, edge_index=edge_index, edge_attr=edge_attr)
    if all("global_target_xy" in obs for obs in observations):
        data.target_vec = torch.from_numpy(
            np.stack(
                [
                    np.asarray(obs["global_target_xy"], dtype=np.float32)
                    - np.asarray(obs["global_xy"], dtype=np.float32)
                    for obs in observations
                ]
            )
        ).float()
    if actions is not None:
        data.y = torch.from_numpy(np.array(actions))
    return data


def get_pyg_datalist_from_one_instance(
    dataset_ins,
    obs_radius: int,
    feature_channels=DEFAULT_CHANNELS,
    communication_radius: float | None = None,
    *,
    parent_instance_id: str | None = None,
) -> list[Data]:
    observations_ins, actions_ins, _ = dataset_ins
    trajectory_instance_id = instance_id_from_observations(
        observations_ins[0], obs_radius
    )
    if parent_instance_id is None:
        parent_instance_id = trajectory_instance_id
    channels = normalise_channels(feature_channels)
    cost_to_go_matrices = (
        get_cost_to_go_matrices(observations_ins[0])
        if "cost_to_go" in channels
        else None
    )
    params = dict(
        obs_radius=obs_radius,
        cost_to_go_matrices=cost_to_go_matrices,
        feature_channels=channels,
        communication_radius=communication_radius,
    )
    data_list = [
        get_pyg_data_from_observations(observations=o, actions=a, **params)
        for o, a in zip(observations_ins, actions_ins)
    ]
    for data in data_list:
        data.instance_id = trajectory_instance_id
        data.parent_instance_id = parent_instance_id
    return data_list
