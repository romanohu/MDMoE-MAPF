"""k-means hyperedge generation for HMAGAT.

Adapted from ``proroklab/hmagat`` at commit
``f664ae816c7f926606c2b22eef2cb8d92878acf3`` (MIT), file
``hmagat/hypergraph_gen_strategies/base.py`` (``kMeansHyperedgeGenerator``).
This is the strategy the released ``checkpoints/hmagat/best.pt`` was trained and
evaluated with (``--hyperedge_generation_method kmeans``).

The colouring is a property of the map alone, so it is computed once per episode
in :meth:`KMeansHyperedgeGenerator.reset` and reused for every step.  Each step
then only groups the agents inside a communication radius by shared colour.

Upstream constructs ``KMeans`` without ``random_state``, which draws from
NumPy's global RNG.  A fixed ``random_state`` is used instead so evaluation
does not perturb global RNG state.  The restart count remains one.

As upstream's ``get_obstacles(ignore_borders=True)`` does, the planner removes
Pogema observation padding before colouring.  That padding can contain free
cells outside the boundary wall; including them changes the clustering.
Agent coordinates are translated by the same padding width when generating
hyperedges, while local observation features retain their original coordinates.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

HyperedgeIndices = tuple[list[int], list[int]]
_SEED_MODULUS = 2**32


class KMeansHyperedgeGenerator:
    """Group communicating agents into hyperedges by shared map colour."""

    def __init__(
        self,
        *,
        comm_radius: float = 7.0,
        initial_colour_fraction: float = 0.1,
        final_colour_fraction: float = 0.1,
        num_updates: int = 10,
        wait_one: bool = True,
        seed: int = 42,
    ) -> None:
        if not np.isfinite(comm_radius) or comm_radius <= 0:
            raise ValueError("comm_radius must be finite and positive")
        for name, fraction in (
            ("initial_colour_fraction", initial_colour_fraction),
            ("final_colour_fraction", final_colour_fraction),
        ):
            if not np.isfinite(fraction) or not 0.0 < fraction <= 1.0:
                raise ValueError(f"{name} must be in (0, 1]")
        if int(num_updates) < 0:
            raise ValueError("num_updates must be non-negative")

        self.comm_radius = float(comm_radius)
        self.initial_colour_fraction = float(initial_colour_fraction)
        self.final_colour_fraction = float(final_colour_fraction)
        self.num_updates = int(num_updates)
        self.wait_one = bool(wait_one)
        # Episode seeds come from Pogema grid configs and routinely exceed
        # 32 bits, which scikit-learn's random_state rejects.  Folding keeps
        # the seed deterministic and inside the accepted range.
        self.seed = int(seed) % _SEED_MODULUS
        self._padding = 0
        self.obstacles: np.ndarray | None = None
        self.colourings: np.ndarray | None = None

    # --- colouring ---------------------------------------------------------
    def reset(self, obstacles: np.ndarray, *, padding: int = 0) -> None:
        """Colour the unpadded map; positions retain their input-map coordinates."""
        obstacles = np.asarray(obstacles)
        if obstacles.ndim != 2:
            raise ValueError("obstacles must be a 2-D map")
        if padding < 0:
            raise ValueError("padding must be non-negative")
        if padding:
            obstacles = obstacles[padding:-padding, padding:-padding]
        obstacles = (obstacles != 0).astype(np.int64)
        if not obstacles.size or not np.any(obstacles == 0):
            raise ValueError("obstacles must contain at least one free cell")
        self.obstacles = obstacles
        self._padding = padding
        self.colourings = self._colour_grid(obstacles)

    def _colour_grid(self, obstacles: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        free_cells = np.argwhere(obstacles == 0)
        num_free = len(free_cells)

        # Upstream truncates towards zero; clamp so degenerate maps stay valid.
        num_colours = max(1, int(num_free * self.initial_colour_fraction))
        num_final_colours = max(1, int(num_free * self.final_colour_fraction))
        num_clusters = min(2 * num_final_colours, num_free)
        num_final_colours = min(num_final_colours, num_clusters)

        colours = np.zeros((*obstacles.shape, num_colours))
        seeds = rng.permutation(free_cells)
        for index in range(min(num_colours, num_free)):
            row, column = seeds[index]
            colours[row, column, index] = 1.0
        for _ in range(self.num_updates):
            colours = self._diffuse(colours, obstacles)

        # n_init=1 matches what upstream actually runs: it passes no n_init, and
        # scikit-learn's "auto" default is a single restart for k-means++.  A
        # fixed random_state keeps that one restart deterministic.  Restarting
        # ten times instead costs roughly 9x the wall clock on a 48x48 map and
        # buys nothing.
        clusterer = KMeans(
            n_clusters=num_clusters,
            max_iter=100,
            n_init=1,
            random_state=self.seed,
        ).fit(colours[obstacles == 0])
        one_hot = np.eye(num_clusters)[clusterer.labels_]

        # Keep only the most populous half of the clusters, as upstream does.
        order = np.argsort(np.sum(one_hot, axis=0))
        colourings = np.zeros((*obstacles.shape, num_final_colours))
        colourings[obstacles == 0] = one_hot[:, order[-num_final_colours:]]

        # Soft boundaries: diffuse the surviving colours into the cells whose
        # cluster was discarded, freezing everything already coloured.
        frozen = np.sum(colourings, axis=-1) + obstacles
        for _ in range(int(np.sum(1 - frozen))):
            if self.wait_one and np.all(np.sum(colourings, axis=-1) + obstacles > 0):
                break
            colourings = self._diffuse(colourings, frozen)
        return colourings > 0

    @staticmethod
    def _diffuse(colours: np.ndarray, frozen: np.ndarray) -> np.ndarray:
        """One round of "become the mean of your four neighbours"."""
        updated = colours.copy()
        updated[:-1] += colours[1:]
        updated[1:] += colours[:-1]
        updated[:, :-1] += colours[:, 1:]
        updated[:, 1:] += colours[:, :-1]

        totals = np.sum(updated, axis=-1, keepdims=True)
        updated /= np.where(totals, totals, 1)
        updated[frozen == 1] = colours[frozen == 1]
        return updated

    # --- per-step incidence ------------------------------------------------
    def __call__(
        self, positions: np.ndarray
    ) -> tuple[HyperedgeIndices, HyperedgeIndices]:
        """Return ``((tail, head), (hyperedge, owner))`` incidence index lists."""
        if self.colourings is None:
            raise RuntimeError("reset(obstacles) must be called before generation")

        positions = np.asarray(positions, dtype=np.int64)
        if positions.ndim != 2 or positions.shape[1] != 2:
            raise ValueError("positions must have shape [num_agents, 2]")
        positions = positions - self._padding

        deltas = positions[None] - positions[:, None]
        distances = np.sum(deltas**2, axis=-1) ** 0.5
        neighbours = distances <= self.comm_radius
        # Every hyperedge gains its head agent explicitly below, so the head is
        # excluded from its own neighbour set here.
        np.fill_diagonal(neighbours, False)

        tail: list[int] = []
        head: list[int] = []
        hyperedge_index: list[int] = []
        hyperedge_owner: list[int] = []
        offset = 0

        for agent in range(len(positions)):
            mapping = np.arange(len(positions))[neighbours[agent]]
            if not len(mapping):
                continue
            neighbour_positions = positions[neighbours[agent]]
            local_colours = self.colourings[
                neighbour_positions[:, 0], neighbour_positions[:, 1]
            ]
            local_colours = local_colours[:, np.sum(local_colours, axis=0) > 0]

            groups = _unique_groups(local_colours)
            for group_index, group in enumerate(groups):
                for member in sorted(group):
                    tail.append(int(mapping[member]))
                    head.append(offset + group_index)
                tail.append(agent)
                head.append(offset + group_index)
                hyperedge_index.append(offset + group_index)
                hyperedge_owner.append(agent)
            offset += len(groups)

        return (tail, head), (hyperedge_index, hyperedge_owner)


def _unique_groups(local_colours: np.ndarray) -> list[set[int]]:
    """Distinct sets of neighbour indices sharing a colour, order preserved."""
    groups: list[set[int]] = []
    for column in range(local_colours.shape[1]):
        group = set(np.nonzero(local_colours[:, column])[0].tolist())
        if group not in groups:
            groups.append(group)
    return groups
