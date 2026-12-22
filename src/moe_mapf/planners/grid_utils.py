"""Shared grid validation and spatial helpers for external MAPF planners."""

import numpy as np


def read_global_mapf_state(
    observations: list[dict],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return bool obstacles and int64 positions/targets after strict checks."""
    if not observations:
        raise ValueError("observations must be non-empty")

    obstacles: np.ndarray | None = None
    positions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    validated_maps: set[int] = set()

    for observation in observations:
        for field in ("global_obstacles", "global_xy", "global_target_xy"):
            if field not in observation:
                raise ValueError(f"{field} is required")

        raw_obstacles = observation["global_obstacles"]
        # Observations retain these objects throughout this call. Revalidate on
        # the next call so in-place changes are never hidden by an episode cache.
        if id(raw_obstacles) not in validated_maps:
            candidate_obstacles = _obstacle_array(raw_obstacles)
            if obstacles is None:
                obstacles = candidate_obstacles.copy()
            elif candidate_obstacles.shape != obstacles.shape or not np.array_equal(
                candidate_obstacles, obstacles
            ):
                raise ValueError("global_obstacles must be identical across observations")
            validated_maps.add(id(raw_obstacles))

        positions.append(_integer_coordinate(observation["global_xy"], "global_xy"))
        targets.append(
            _integer_coordinate(observation["global_target_xy"], "global_target_xy")
        )

    assert obstacles is not None
    positions_array = np.asarray(positions, dtype=np.int64)
    targets_array = np.asarray(targets, dtype=np.int64)
    if len(positions_array) != len(targets_array):
        raise ValueError("global_xy and global_target_xy agent counts must match")

    _validate_free_coordinates(obstacles, positions_array, "global_xy")
    _validate_free_coordinates(obstacles, targets_array, "global_target_xy")
    return obstacles, positions_array, targets_array


def _integer_coordinate(value: object, field: str) -> np.ndarray:
    try:
        coordinate = np.asarray(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{field} must contain exactly two integer coordinates"
        ) from error
    if coordinate.shape != (2,) or not np.issubdtype(coordinate.dtype, np.integer):
        raise ValueError(f"{field} must contain exactly two integer coordinates")
    return coordinate.astype(np.int64, copy=False)


def _obstacle_array(value: object) -> np.ndarray:
    try:
        obstacles = np.asarray(value)
    except (TypeError, ValueError) as error:
        raise ValueError("global_obstacles must be a rectangular 2D array") from error
    if obstacles.ndim != 2:
        raise ValueError("global_obstacles must be a rectangular 2D array")
    if not (
        np.issubdtype(obstacles.dtype, np.bool_)
        or np.issubdtype(obstacles.dtype, np.integer)
        or np.issubdtype(obstacles.dtype, np.floating)
    ):
        raise ValueError("global_obstacles must use a boolean or real numeric dtype")
    if not np.all(np.isfinite(obstacles)):
        raise ValueError("global_obstacles values must be finite")
    if not np.all((obstacles == 0) | (obstacles == 1)):
        raise ValueError("global_obstacles values must be 0 or 1")
    return obstacles.astype(bool, copy=False)


def _validate_free_coordinates(
    obstacles: np.ndarray, coordinates: np.ndarray, field: str
) -> None:
    height, width = obstacles.shape
    for row, col in coordinates:
        if not (0 <= row < height and 0 <= col < width):
            raise ValueError(f"{field} coordinates must be in bounds")
        if obstacles[row, col]:
            raise ValueError(f"{field} coordinates must be on free cells")
