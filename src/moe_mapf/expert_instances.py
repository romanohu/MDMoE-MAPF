"""Reconstruct a Pogema configuration from global MAPF observations."""

from __future__ import annotations

import numpy as np
from pogema import GridConfig

from moe_mapf.planners.grid_utils import read_global_mapf_state


def grid_config_from_observations(
    observations: list[dict],
    template: GridConfig,
    max_episode_steps: int,
) -> GridConfig:
    """Rebuild an unpadded Pogema configuration from a global MAPF observation."""
    obstacles, positions, targets = read_global_mapf_state(observations)
    radius = int(template.obs_radius)
    if radius < 0:
        raise ValueError("template.obs_radius must be non-negative")
    if radius:
        if min(obstacles.shape) <= 2 * radius:
            raise ValueError("global_obstacles is too small for the observation border")
        obstacles = obstacles[radius:-radius, radius:-radius]
    positions = positions - radius
    targets = targets - radius

    height, width = obstacles.shape
    for name, coordinates in (("agents", positions), ("targets", targets)):
        if (
            np.any(coordinates < 0)
            or np.any(coordinates[:, 0] >= height)
            or np.any(coordinates[:, 1] >= width)
        ):
            raise ValueError(f"{name} coordinates lie inside observation padding")

    payload = template.model_dump()
    if payload.get("integration") is None:
        payload.pop("integration")
    payload.update(
        map=obstacles.astype(np.int8).tolist(),
        map_name=None,
        width=width,
        height=height,
        size=max(height, width),
        agents_xy=[tuple(map(int, coordinate)) for coordinate in positions],
        targets_xy=[tuple(map(int, coordinate)) for coordinate in targets],
        num_agents=len(positions),
        possible_agents_xy=None,
        possible_targets_xy=None,
        max_episode_steps=int(max_episode_steps),
    )
    return GridConfig(**payload)
