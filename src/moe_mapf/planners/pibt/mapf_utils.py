from typing import TypeAlias

import numpy as np


Grid: TypeAlias = np.ndarray
Coord: TypeAlias = tuple[int, int]
Config: TypeAlias = list[Coord]


def is_valid_coord(grid: Grid, coord: Coord) -> bool:
    row, col = coord
    return (
        0 <= row < grid.shape[0] and 0 <= col < grid.shape[1] and bool(grid[row, col])
    )


def get_neighbors(
    grid: Grid,
    coord: Coord,
    moves: np.ndarray,
) -> tuple[list[Coord], list[int], np.ndarray]:
    if not is_valid_coord(grid, coord):
        return [], [], np.zeros(len(moves), dtype=bool)

    row, col = coord
    neighbors: list[Coord] = []
    action_ids: list[int] = []
    mask = np.zeros(len(moves), dtype=bool)
    for action_id, (delta_row, delta_col) in enumerate(moves):
        destination = (row + int(delta_row), col + int(delta_col))
        if is_valid_coord(grid, destination):
            neighbors.append(destination)
            action_ids.append(action_id)
            mask[action_id] = True
    return neighbors, action_ids, mask
