"""Episode rollout and solution-quality metrics, shared by all planners."""

from typing import Any

import numpy as np
import torch
from pogema import AnimationConfig, AnimationMonitor, pogema_v0

from .features import get_start_goal_distances
from .inference import NeuralPlanner
from .utils import suppress_stdout


class RolloutMetrics:
    """Evaluation-only O(N + map size) state; no per-step observation history."""

    def __init__(self):
        self.initial_observations = None
        self.distances = None
        self.last_away = None
        self.steps = 0
        self.solved = False
        self.final_on_goal = None

    def update(self, observations, terminated, planner=None):
        if self.initial_observations is None:
            obstacles = np.asarray(observations[0]["global_obstacles"]).copy()
            self.initial_observations = [
                {"global_obstacles": obstacles,
                 "global_xy": tuple(obs["global_xy"]),
                 "global_target_xy": tuple(obs["global_target_xy"])}
                for obs in observations
            ]
            self.last_away = np.full(len(observations), -1, dtype=np.int64)
            cached_distances = getattr(planner, "cached_distances", None)
            if cached_distances is not None:
                self.distances = cached_distances(observations)
        away = np.fromiter(
            (tuple(obs["global_xy"]) != tuple(obs["global_target_xy"])
             for obs in observations), dtype=bool, count=len(observations),
        )
        self.last_away[away] = self.steps
        self.steps += 1
        self.solved = all(terminated)

    def finalize(self, observations):
        """Capture the final goal mask once, including the last executed move."""
        self.final_on_goal = np.fromiter(
            (tuple(obs["global_xy"]) == tuple(obs["global_target_xy"])
             for obs in observations), dtype=bool, count=len(observations),
        )

    def solution_quality(self):
        if not self.steps:
            raise ValueError("metrics require a non-empty rollout")
        if self.distances is None:
            # Keep this fallback after rollout, outside elapsed_sec, as before.
            self.distances = get_start_goal_distances(self.initial_observations)
        return _solution_quality(
            self.solved,
            int((self.last_away + 1).sum()) if self.solved else 0,
            self.steps if self.solved else 0,
            self.distances,
        )

    def pogema_solution_quality(self, *, horizon):
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        if not self.steps:
            raise ValueError("official metrics require a non-empty rollout")
        if self.final_on_goal is None:
            raise ValueError("final observations are required for paper metrics")
        costs = np.where(self.final_on_goal, np.maximum(1, self.last_away + 1), horizon)
        lower_bound = self.solution_quality()["sum_of_costs_lb"]
        cost = int(costs.sum())
        return dict(CSR=float(self.solved), SoC=int(costs.sum()),
                    goal_fraction=float(self.final_on_goal.mean()),
                    normalized_SoC=(cost / lower_bound if lower_bound else
                                    (0.0 if cost == 0 else float("nan"))),
                    official_makespan=self.steps if self.solved else int(horizon))


def run_planner(planner, grid_config, max_episodes: int = 128, animation: bool = False,
                *, metrics: RolloutMetrics | None = None, record_history: bool = True):
    """Roll out any planner (``reset_states`` + ``act``) on one instance.

    Returns ``(env, all_actions, all_observations, all_terminated)``. Evaluation
    may supply a metrics recorder and disable history (the three lists are empty).
    """
    env = pogema_v0(grid_config=grid_config)
    if animation:
        # Pogema's default monitor writes completed episodes to ``./renders``.
        # Rollout callers own their output paths, so keep recording enabled but
        # disable that implicit cwd-relative save.  ``env.save_animation(path)``
        # remains available for an explicit, run-specific destination.
        env = AnimationMonitor(
            env,
            animation_config=AnimationConfig(save_every_idx_episode=None),
        )
    obs, _ = env.reset()
    planner.reset_states(env=env)

    all_actions, all_observations, all_terminated = [], [], []
    for _ in range(max_episodes):
        actions = planner.act(obs)
        if record_history:
            all_observations.append(obs)
            all_actions.append(actions)
        next_obs, _, terminated, truncated, _ = env.step(actions)
        if record_history:
            all_terminated.append(terminated)
        if metrics is not None:
            metrics.update(obs, terminated, planner)
        obs = next_obs
        if all(terminated) or all(truncated):
            break
    if metrics is not None:
        metrics.finalize(obs)
    return env, all_actions, all_observations, all_terminated


@torch.no_grad()
def run_neural_policy(
    model,
    grid_config,
    animation: bool = False,
    max_episodes: int = 128,
    device: str = "cpu",
    sampling: str = "probabilistic",
    sampling_temperature: float = 1.0,
    obs_radius: int | None = None,
    communication_radius: float | None = None,
    collision_shielding: str = "naive",
    seed: int = 0,
    **_,
):
    """Convenience wrapper: roll out a raw MAGATPlanner-family model."""
    planner = NeuralPlanner(
        model,
        device=device,
        sampling=sampling,
        sampling_temperature=sampling_temperature,
        obs_radius=obs_radius,
        communication_radius=communication_radius,
        collision_shielding=collision_shielding,
        seed=seed,
    )
    return run_planner(
        planner, grid_config, max_episodes=max_episodes, animation=animation
    )


@suppress_stdout()
def run_full_horizon_planner(planner, grid_config, animation=False, max_episodes=256):
    """Roll out a search planner (e.g. LaCAM) that plans a full horizon."""
    return run_planner(
        planner, grid_config, max_episodes=max_episodes, animation=animation
    )


def get_sum_of_costs(all_actions, all_observations, all_terminated) -> int:
    if not all(all_terminated[-1]):
        return 0
    cost = 0
    N = len(all_observations[0])
    T = len(all_observations)
    for i in range(N):
        c = T
        for t in reversed(range(T)):
            obs = all_observations[t][i]
            if obs["global_xy"] != obs["global_target_xy"]:
                break
            c = t
        cost += c
    return cost


def get_makespan(all_actions, all_observations, all_terminated) -> int:
    if not all(all_terminated[-1]):
        return 0
    return len(all_actions)


def get_solution_quality(
    all_actions, all_observations, all_terminated, **_
) -> dict[str, Any]:
    res = (all_actions, all_observations, all_terminated)
    dist_start_goal = get_start_goal_distances(all_observations[0])
    return _solution_quality(
        all(all_terminated[-1]), get_sum_of_costs(*res), get_makespan(*res),
        dist_start_goal,
    )


def _solution_quality(solved, sum_of_costs, makespan, dist_start_goal):
    sum_of_costs_lb = sum(dist_start_goal)
    makespan_lb = max(dist_start_goal)

    return dict(
        solved=solved,
        sum_of_costs=sum_of_costs,
        sum_of_costs_lb=sum_of_costs_lb,
        sum_of_costs_subopt=sum_of_costs / sum_of_costs_lb if sum_of_costs_lb else 0.0,
        makespan=makespan,
        makespan_lb=makespan_lb,
        makespan_subopt=makespan / makespan_lb if makespan_lb else 0.0,
    )
