"""Grid configuration generators used by collection, training, and evaluation.

Warehouse and room maps use the ranged settings and generators provided by
``pogema-toolbox`` directly, including the paper and dense presets.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pogema import GridConfig
from pogema.generator import generate_positions_and_targets_fast
from pogema_toolbox.generators.maze_generator import MazeGenerator, MazeRangeSettings
from pogema_toolbox.generators.random_generator import MapRangeSettings, generate_map
from pogema_toolbox.generators.room_generator import (
    RoomRangeSettings,
    generate_room,
)
from pogema_toolbox.generators.warehouse_generator import (
    WarehouseRangeSettings,
    generate_warehouse,
)


@dataclass
class PredefinedMapRangeSettings:
    map_fpaths: list[str]

    def sample(self, seed: int) -> dict[str, Path]:
        if not self.map_fpaths:
            raise ValueError("map_fpaths must not be empty")
        rng = np.random.default_rng(seed)
        return {"map_fpath": Path(rng.choice(self.map_fpaths))}


_OBSTACLE_TOKENS = {"#", "@", "T", "O"}


def _grid_to_obstacles(grid_map) -> list[list[int]]:
    """Normalise every toolbox/map-file representation to rectangular 0/1 rows."""
    if isinstance(grid_map, np.ndarray):
        rows = grid_map.tolist()
    elif isinstance(grid_map, str):
        rows = [line for line in grid_map.splitlines() if line]
    else:
        rows = list(grid_map)
    if not rows:
        raise ValueError("generated map must not be empty")

    obstacles: list[list[int]] = []
    for row in rows:
        cells = list(row)
        obstacles.append(
            [
                int(cell in _OBSTACLE_TOKENS)
                if isinstance(cell, str)
                else int(bool(cell))
                for cell in cells
            ]
        )
    width = len(obstacles[0])
    if width == 0 or any(len(row) != width for row in obstacles):
        raise ValueError("generated map must be a non-empty rectangular grid")
    return obstacles


def generate_grid_config_from_env(env, max_episode_steps=None):
    config = env.grid.config
    if max_episode_steps is None:
        max_episode_steps = config.max_episode_steps
    return GridConfig(
        num_agents=config.num_agents,
        size=config.size,
        density=config.density,
        seed=config.seed,
        max_episode_steps=max_episode_steps,
        obs_radius=config.obs_radius,
        observation_type=config.observation_type,
        collision_system=config.collision_system,
        on_target=config.on_target,
        map=env.grid.get_obstacles(ignore_borders=True).tolist(),
        agents_xy=env.grid.get_agents_xy(ignore_borders=True),
        targets_xy=env.grid.get_targets_xy(ignore_borders=True),
    )


def get_obstacles_from_mapfile(map_fpath: Path | str) -> list[list[int]]:
    lines = Path(map_fpath).read_text(encoding="utf-8").splitlines()
    try:
        map_start = next(i for i, line in enumerate(lines) if line.strip() == "map") + 1
    except StopIteration as exc:
        raise ValueError(f"No 'map' section found in {map_fpath}") from exc
    return _grid_to_obstacles(lines[map_start:])


def _can_place_agents(grid_config: GridConfig) -> bool:
    """Return whether Pogema can place all requested start/goal pairs."""
    agents_xy = getattr(grid_config, "agents_xy", None)
    targets_xy = getattr(grid_config, "targets_xy", None)
    if agents_xy is not None or targets_xy is not None:
        return (
            agents_xy is not None
            and targets_xy is not None
            and len(agents_xy) >= grid_config.num_agents
            and len(targets_xy) >= grid_config.num_agents
        )
    possible_agents = getattr(grid_config, "possible_agents_xy", None)
    possible_targets = getattr(grid_config, "possible_targets_xy", None)
    if possible_agents is not None or possible_targets is not None:
        return (
            possible_agents is not None
            and possible_targets is not None
            and len(possible_agents) >= grid_config.num_agents
            and len(possible_targets) >= grid_config.num_agents
        )
    if grid_config.map is None:
        return True
    try:
        starts, finishes = generate_positions_and_targets_fast(
            np.asarray(grid_config.map, dtype=np.int32), grid_config
        )
    except (OverflowError, ValueError):
        return False
    return (
        len(starts) == grid_config.num_agents
        and len(finishes) == grid_config.num_agents
    )


def _generate_grid(range_setting, map_seed: int):
    setting = range_setting.sample(map_seed)
    if isinstance(range_setting, MazeRangeSettings):
        return MazeGenerator.generate_maze(**setting)
    if isinstance(range_setting, MapRangeSettings):
        return generate_map(setting)
    if isinstance(range_setting, WarehouseRangeSettings):
        return generate_warehouse(**setting)
    if isinstance(range_setting, RoomRangeSettings):
        return generate_room(**setting)
    if isinstance(range_setting, PredefinedMapRangeSettings):
        return get_obstacles_from_mapfile(**setting)
    raise TypeError(f"unsupported map range setting: {type(range_setting).__name__}")


def grid_config_generator_factory(
    cands_num_agents: list[int],
    map_type_probs: list[float],
    map_types: list,
    max_attempts: int = 50,
    **kwargs,
):
    """Build a deterministic retrying grid generator.

    The returned callable accepts ``num_agents=`` so collectors can enforce an
    accepted-sample quota for every candidate agent count.
    """
    candidates = [int(value) for value in cands_num_agents]
    if not candidates or any(value <= 0 for value in candidates):
        raise ValueError("cands_num_agents must contain positive integers")
    if len(set(candidates)) != len(candidates):
        raise ValueError("cands_num_agents must not contain duplicates")
    if not map_types:
        raise ValueError("map_types must not be empty")
    probabilities = np.asarray(map_type_probs, dtype=float)
    if probabilities.shape != (len(map_types),):
        raise ValueError(
            "map_type_probs must contain exactly one probability per map type"
        )
    probability_sum = probabilities.sum()
    if (
        not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or not np.isfinite(probability_sum)
        or probability_sum <= 0
    ):
        raise ValueError(
            "map_type_probs must be finite, non-negative, and have a positive sum"
        )
    probabilities = probabilities / probability_sum
    if max_attempts <= 0:
        raise ValueError("max_attempts must be positive")

    def generate(seed, num_agents: int | None = None):
        if num_agents is not None and int(num_agents) not in candidates:
            raise ValueError(
                f"num_agents={num_agents} is not in cands_num_agents={candidates}"
            )
        rng = np.random.default_rng(seed)
        for _ in range(max_attempts):
            selected_num_agents = (
                int(num_agents)
                if num_agents is not None
                else int(rng.choice(candidates))
            )
            map_index = int(rng.choice(len(map_types), p=probabilities))
            map_seed = int(rng.integers(0, np.iinfo(np.int32).max))
            grid_map = _generate_grid(map_types[map_index], map_seed)
            grid_config = GridConfig(
                seed=int(seed),
                num_agents=selected_num_agents,
                observation_type="MAPF",
                on_target="nothing",
                map=_grid_to_obstacles(grid_map),
                **kwargs,
            )
            if _can_place_agents(grid_config):
                return grid_config
        return None

    return generate
