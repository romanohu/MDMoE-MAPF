from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .mapf_utils import Coord, Grid, get_neighbors, is_valid_coord


_CARDINAL_MOVES = np.asarray(
    ((-1, 0), (1, 0), (0, -1), (0, 1)),
    dtype=np.int64,
)


@dataclass
class DistTable:
    grid: Grid
    goal: Coord
    frontier: deque[Coord] = field(init=False)
    table: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.frontier = deque([self.goal])
        self.table = np.full(self.grid.shape, self.grid.size, dtype=np.int64)
        self.table[self.goal] = 0

    def get(self, target: Coord) -> int:
        if not is_valid_coord(self.grid, target):
            return int(self.grid.size)
        if self.table[target] < self.table.size:
            return int(self.table[target])

        while self.frontier:
            current = self.frontier.popleft()
            distance = int(self.table[current])
            neighbors, _, _ = get_neighbors(
                self.grid,
                current,
                _CARDINAL_MOVES,
            )
            for neighbor in neighbors:
                if distance + 1 < self.table[neighbor]:
                    self.table[neighbor] = distance + 1
                    self.frontier.append(neighbor)
            if current == target:
                return distance
        return int(self.grid.size)
