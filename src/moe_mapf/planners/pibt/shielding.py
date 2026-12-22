from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import torch

from moe_mapf.planners.grid_utils import read_global_mapf_state

from .instance import PIBTInstance, PIBTRankingTrace


POGEMA_MOVES = np.asarray(
    ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)),
    dtype=np.int64,
)


def _grid_config(env):
    if env is None:
        return None

    pending = [env]
    visited: set[int] = set()
    while pending:
        candidate = pending.pop()
        candidate_id = id(candidate)
        if candidate_id in visited:
            continue
        visited.add(candidate_id)

        config = getattr(candidate, "grid_config", None)
        if config is not None:
            return config
        for attribute in ("unwrapped", "env"):
            wrapped = getattr(candidate, attribute, None)
            if wrapped is not None:
                pending.append(wrapped)
    return None


class PIBTActionSelector:
    def __init__(
        self,
        *,
        sampling: str,
        sampling_temperature: float,
        seed: int,
    ) -> None:
        if sampling not in {"deterministic", "probabilistic"}:
            raise ValueError("PIBT sampling must be 'deterministic' or 'probabilistic'")
        if sampling == "probabilistic" and (
            not np.isfinite(sampling_temperature) or sampling_temperature <= 0
        ):
            raise ValueError("PIBT sampling_temperature must be finite and positive")

        self.sampling = sampling
        self.sampling_temperature = float(sampling_temperature)
        self.fallback_seed = int(seed)
        self.episode_seed = self.fallback_seed
        self.moves = POGEMA_MOVES.copy()
        self.instance: PIBTInstance | None = None
        self.obstacles: np.ndarray | None = None
        self.targets: np.ndarray | None = None

    def reset(self, env=None, sampling_seed: int | None = None) -> None:
        config = _grid_config(env)
        self.episode_seed = self.fallback_seed
        self.moves = POGEMA_MOVES.copy()
        if config is not None:
            if getattr(config, "on_target", "nothing") != "nothing":
                raise ValueError(
                    "PIBT collision shielding requires on_target='nothing'"
                )
            config_seed = getattr(config, "seed", None)
            if config_seed is not None:
                self.episode_seed = int(config_seed)
            self.moves = np.asarray(
                getattr(config, "MOVES", POGEMA_MOVES),
                dtype=np.int64,
            )
        if sampling_seed is not None:
            self.episode_seed = int(sampling_seed)

        if self.moves.shape != (5, 2) or not np.array_equal(self.moves, POGEMA_MOVES):
            raise ValueError("PIBT requires Pogema moves [wait, up, down, left, right]")

        self.instance = None
        self.obstacles = None
        self.targets = None

    def _initialize(
        self,
        obstacles: np.ndarray,
        positions: np.ndarray,
        targets: np.ndarray,
        initial_distances=None,
    ) -> None:
        if len({tuple(position) for position in positions.tolist()}) != len(positions):
            raise ValueError("PIBT agent positions must be unique")

        self.obstacles = obstacles.copy()
        self.targets = targets.copy()
        self.instance = PIBTInstance(
            grid=~obstacles,
            starts=[tuple(map(int, row)) for row in positions],
            goals=[tuple(map(int, row)) for row in targets],
            moves=self.moves,
            sampling=self.sampling,
            seed=self.episode_seed,
            initial_distances=initial_distances,
        )

    def _validated_instance(
        self,
        action_scores: torch.Tensor,
        observations: list[dict],
        initial_distances=None,
        timing=None,
    ) -> PIBTInstance:
        obstacles, positions, targets = read_global_mapf_state(observations)
        if not isinstance(action_scores, torch.Tensor):
            raise ValueError("PIBT action_scores must be a torch.Tensor")
        if action_scores.shape != (len(positions), 5):
            raise ValueError(
                "PIBT action_scores must have shape "
                f"[{len(positions)}, 5], got {tuple(action_scores.shape)}"
            )
        if not torch.isfinite(action_scores).all():
            raise ValueError("PIBT action_scores must be finite")

        if self.instance is None:
            with timing.measure("pibt_init") if timing else nullcontext():
                self._initialize(obstacles, positions, targets, initial_distances)
        assert self.instance is not None
        assert self.obstacles is not None
        assert self.targets is not None

        if len(positions) != self.instance.agent_count:
            raise ValueError(
                "PIBT agent count changed during an episode: "
                f"expected {self.instance.agent_count}, "
                f"received {len(positions)}"
            )
        if not np.array_equal(obstacles, self.obstacles):
            raise ValueError("PIBT obstacle map changed during an episode")
        if not np.array_equal(targets, self.targets):
            raise ValueError("PIBT targets changed during an episode")

        observed = [tuple(map(int, row)) for row in positions]
        if observed != self.instance.state:
            mismatch = next(
                index
                for index, (actual, expected) in enumerate(
                    zip(observed, self.instance.state, strict=True)
                )
                if actual != expected
            )
            raise ValueError(
                f"PIBT agent {mismatch} position mismatch: "
                f"expected {self.instance.state[mismatch]}, "
                f"observed {observed[mismatch]}"
            )
        return self.instance

    def select(
        self,
        action_scores: torch.Tensor,
        observations: list[dict],
        *,
        initial_distances=None,
        timing=None,
    ) -> list[int]:
        instance = self._validated_instance(action_scores, observations, initial_distances, timing)

        scores = action_scores.detach().cpu()
        if self.sampling == "probabilistic":
            scores = torch.softmax(
                scores / self.sampling_temperature,
                dim=-1,
            )
        score_array = scores.numpy()
        with timing.measure("pibt") if timing else nullcontext():
            actions = instance.step(score_array)
        return [int(action) for action in actions]

    def select_with_trace(
        self,
        action_logits: torch.Tensor,
        observations: list[dict],
        *,
        initial_distances=None,
    ) -> tuple[list[int], tuple[PIBTRankingTrace, ...]]:
        instance = self._validated_instance(action_logits, observations, initial_distances)
        actions, trace = instance.step_with_trace(
            action_logits.detach().cpu().numpy(),
            self.sampling_temperature,
        )
        return [int(action) for action in actions], trace


def build_pibt_action_selector(
    *,
    collision_shielding: str,
    sampling: str,
    sampling_temperature: float,
    seed: int,
) -> PIBTActionSelector | None:
    if collision_shielding == "naive":
        return None
    if collision_shielding != "pibt":
        raise ValueError(
            "collision_shielding must be either 'naive' or 'pibt', "
            f"received {collision_shielding!r}"
        )
    return PIBTActionSelector(
        sampling=sampling,
        sampling_temperature=sampling_temperature,
        seed=seed,
    )
