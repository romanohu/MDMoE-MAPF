from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from .dist_table import DistTable
from .mapf_utils import Config, Coord, Grid, get_neighbors

# Small enough to leave the ordering of the actions the policy actually scored
# untouched, large enough to survive the renormalisation that follows.
_MIN_TRANSITION_PROBABILITY = 1e-12


@dataclass(frozen=True)
class PIBTRankingTrace:
    agent_id: int
    action_order: tuple[int, ...]
    prefix_length: int

    def __post_init__(self) -> None:
        if self.agent_id < 0:
            raise ValueError("trace agent_id must be non-negative")
        if not self.action_order or len(set(self.action_order)) != len(
            self.action_order
        ):
            raise ValueError("trace action_order must contain unique actions")
        if not 1 <= self.prefix_length <= len(self.action_order):
            raise ValueError("trace prefix_length must be within action_order")


class PIBTInstance:
    def __init__(
        self,
        grid: Grid,
        starts: Config,
        goals: Config,
        moves: np.ndarray,
        sampling: str,
        seed: int = 0,
        *,
        initial_distances=None,
    ) -> None:
        self.grid = np.asarray(grid, dtype=bool)
        self.starts = list(starts)
        self.goals = list(goals)
        self.agent_count = len(starts)
        self.moves = np.asarray(moves, dtype=np.int64)
        self.sampling = sampling
        self.rng = np.random.default_rng(seed)

        self.nil_agent = self.agent_count
        self.nil_coord: Coord = tuple(self.grid.shape)
        self.occupied_now = np.full(
            self.grid.shape,
            self.nil_agent,
            dtype=np.int64,
        )
        self.occupied_next = np.full(
            self.grid.shape,
            self.nil_agent,
            dtype=np.int64,
        )

        if initial_distances is None:
            # Only initial priorities need these tables. Release each one before
            # searching the next goal rather than retaining N full grid arrays.
            initial_distances = [
                DistTable(self.grid, goal).get(start)
                for goal, start in zip(self.goals, self.starts, strict=True)
            ]
        distances = np.asarray(initial_distances, dtype=np.float64)
        if (distances.shape != (self.agent_count,)
                or np.isnan(distances).any() or (distances < 0).any()):
            raise ValueError("initial_distances must contain one non-negative distance per agent")
        distances = np.where(np.isposinf(distances), self.grid.size, distances)
        self.priorities = [float(distance) / self.grid.size for distance in distances]
        self.state = list(self.starts)
        self.actions = np.zeros(self.agent_count, dtype=np.int64)
        self.reached_goals = self.state == self.goals

    def _candidate_ids(
        self,
        agent_id: int,
        action_ids: list[int],
        valid_mask: np.ndarray,
        transition_probabilities: np.ndarray,
    ) -> list[int]:
        if self.sampling == "deterministic":
            candidate_ids = np.arange(len(action_ids))
            self.rng.shuffle(candidate_ids)
            return sorted(
                candidate_ids.tolist(),
                key=lambda candidate_id: transition_probabilities[
                    agent_id, action_ids[candidate_id]
                ],
                reverse=True,
            )
        if self.sampling != "probabilistic":
            raise ValueError(f"unsupported PIBT sampling mode {self.sampling!r}")

        probabilities = transition_probabilities[agent_id, valid_mask]
        total = float(probabilities.sum())
        if not np.isfinite(total) or float(probabilities.min()) < 0:
            raise ValueError(
                f"PIBT agent {agent_id} valid-action probabilities must be "
                "finite and non-negative"
            )
        if total == 0:
            # A confident policy can put all of its mass on blocked cells and
            # underflow every valid action to zero.  It has expressed no usable
            # preference, so order the valid actions uniformly at random rather
            # than aborting the episode.
            probabilities = np.full(len(action_ids), 1.0 / len(action_ids))
        else:
            probabilities = probabilities / total
            if np.count_nonzero(probabilities) < len(action_ids):
                # Same underflow, but only for some actions.  numpy cannot draw
                # a full permutation unless every entry is positive; flooring
                # keeps those actions available, ranked last.
                probabilities = np.maximum(probabilities, _MIN_TRANSITION_PROBABILITY)
                probabilities = probabilities / probabilities.sum()
        return self.rng.choice(
            np.arange(len(action_ids)),
            size=len(action_ids),
            replace=False,
            p=probabilities,
            shuffle=False,
        ).tolist()

    def _candidate_ids_from_logits(
        self,
        agent_id: int,
        action_ids: list[int],
        action_logits: np.ndarray,
        sampling_temperature: float,
    ) -> list[int]:
        scaled_logits = np.asarray(
            action_logits[agent_id, action_ids],
            dtype=np.float64,
        ) / sampling_temperature
        scaled_logits -= scaled_logits.max()
        weights = np.exp(scaled_logits, dtype=np.float64)
        remaining = list(range(len(action_ids)))
        candidate_ids: list[int] = []
        while remaining:
            remaining_weights = weights[remaining]
            total = float(remaining_weights.sum())
            if total == 0:
                remaining_logits = scaled_logits[remaining]
                remaining_weights = np.exp(
                    remaining_logits - remaining_logits.max(),
                    dtype=np.float64,
                )
                total = float(remaining_weights.sum())
            selected = int(
                self.rng.choice(
                    len(remaining),
                    p=remaining_weights / total,
                )
            )
            candidate_ids.append(remaining.pop(selected))
        return candidate_ids

    def func_pibt(
        self,
        q_from: Config,
        q_to: Config,
        agent_id: int,
        candidate_orderer: Callable[[int, list[int], np.ndarray], list[int]],
        ranking_trace: list[PIBTRankingTrace] | None = None,
    ) -> bool:
        candidates, action_ids, valid_mask = get_neighbors(
            self.grid,
            q_from[agent_id],
            self.moves,
        )
        candidate_ids = candidate_orderer(
            agent_id,
            action_ids,
            valid_mask,
        )
        action_order = tuple(action_ids[candidate_id] for candidate_id in candidate_ids)
        inspected = 0
        try:
            for candidate_id in candidate_ids:
                inspected += 1
                destination = candidates[candidate_id]
                if self.occupied_next[destination] != self.nil_agent:
                    continue

                occupant = int(self.occupied_now[destination])
                if occupant != self.nil_agent and q_to[occupant] == q_from[agent_id]:
                    continue

                q_to[agent_id] = destination
                self.actions[agent_id] = action_ids[candidate_id]
                self.occupied_next[destination] = agent_id

                if (
                    occupant != self.nil_agent
                    and q_to[occupant] == self.nil_coord
                    and not self.func_pibt(
                        q_from,
                        q_to,
                        occupant,
                        candidate_orderer,
                        ranking_trace,
                    )
                ):
                    continue
                return True

            q_to[agent_id] = q_from[agent_id]
            self.actions[agent_id] = 0
            self.occupied_next[q_from[agent_id]] = agent_id
            return False
        finally:
            if ranking_trace is not None and inspected:
                ranking_trace.append(
                    PIBTRankingTrace(
                        agent_id=agent_id,
                        action_order=action_order,
                        prefix_length=inspected,
                    )
                )

    def _step(
        self,
        q_from: Config,
        priorities: list[float],
        candidate_orderer: Callable[[int, list[int], np.ndarray], list[int]],
        ranking_trace: list[PIBTRankingTrace] | None = None,
    ) -> Config:
        q_to = [self.nil_coord for _ in q_from]
        for agent_id, position in enumerate(q_from):
            self.occupied_now[position] = agent_id

        try:
            order = sorted(
                range(len(q_from)),
                key=lambda agent_id: priorities[agent_id],
                reverse=True,
            )
            for agent_id in order:
                if q_to[agent_id] == self.nil_coord:
                    self.func_pibt(
                        q_from,
                        q_to,
                        agent_id,
                        candidate_orderer,
                        ranking_trace,
                    )
            return q_to
        finally:
            self.occupied_now.fill(self.nil_agent)
            self.occupied_next.fill(self.nil_agent)

    def _step_transaction(
        self,
        candidate_orderer: Callable[[int, list[int], np.ndarray], list[int]],
        ranking_trace: list[PIBTRankingTrace] | None = None,
    ) -> np.ndarray:
        if self.reached_goals:
            return np.zeros(self.agent_count, dtype=np.int64)

        state_before = list(self.state)
        priorities_before = list(self.priorities)
        actions_before = self.actions.copy()
        reached_goals_before = self.reached_goals
        rng_before = deepcopy(self.rng.bit_generator.state)
        self.actions = np.zeros(self.agent_count, dtype=np.int64)
        try:
            next_state = self._step(
                self.state,
                self.priorities,
                candidate_orderer,
                ranking_trace,
            )
            if ranking_trace is not None and sorted(
                item.agent_id for item in ranking_trace
            ) != list(range(self.agent_count)):
                raise RuntimeError("PIBT ranking trace must contain every agent once")
            self.state = next_state
            for agent_id in range(self.agent_count):
                if self.state[agent_id] != self.goals[agent_id]:
                    self.priorities[agent_id] += 1
                else:
                    self.priorities[agent_id] -= np.floor(self.priorities[agent_id])
            self.reached_goals = self.state == self.goals
            return self.actions.copy()
        except Exception:
            self.state = state_before
            self.priorities = priorities_before
            self.actions = actions_before
            self.reached_goals = reached_goals_before
            self.rng.bit_generator.state = rng_before
            self.occupied_now.fill(self.nil_agent)
            self.occupied_next.fill(self.nil_agent)
            raise

    def step(self, transition_probabilities: np.ndarray) -> np.ndarray:
        return self._step_transaction(
            lambda agent_id, action_ids, valid_mask: self._candidate_ids(
                agent_id,
                action_ids,
                valid_mask,
                transition_probabilities,
            )
        )

    def step_with_trace(
        self,
        action_logits: np.ndarray,
        sampling_temperature: float,
    ) -> tuple[np.ndarray, tuple[PIBTRankingTrace, ...]]:
        action_logits = np.asarray(action_logits)
        if action_logits.shape != (self.agent_count, 5):
            raise ValueError(
                "PIBT action_logits must have shape "
                f"[{self.agent_count}, 5], got {action_logits.shape}"
            )
        if not np.isfinite(action_logits).all():
            raise ValueError("PIBT action_logits must be finite")
        if self.sampling != "probabilistic":
            raise ValueError("PIBT ranking trace requires probabilistic sampling")
        if not np.isfinite(sampling_temperature) or sampling_temperature <= 0:
            raise ValueError("PIBT sampling_temperature must be finite and positive")

        ranking_trace: list[PIBTRankingTrace] = []
        actions = self._step_transaction(
            lambda agent_id, action_ids, _valid_mask: self._candidate_ids_from_logits(
                agent_id,
                action_ids,
                action_logits,
                sampling_temperature,
            ),
            ranking_trace,
        )
        return actions, tuple(sorted(ranking_trace, key=lambda item: item.agent_id))
