"""HMAGAT's quality-improvement online expert.

Adapted from ``proroklab/hmagat`` at commit
``f664ae816c7f926606c2b22eef2cb8d92878acf3`` (MIT), file
``hmagat/train_imitation_learning_pyg.py``.

Upstream hangs this off the same online-expert rollouts that collect
failure trajectories, rather than running its own rollout loop: inside one pass
over ``num_run_oe`` instances, a failed rollout is relabelled from its final
state, and -- once the round's success rate has reached
``oe_improve_quality_threshold`` -- a *successful but inefficient* rollout is
relabelled from states the policy itself reached, every ``h`` steps, with a
tightened episode budget so only a strictly better continuation counts.

Both kinds of correction land in the same aggregated dataset, which is what
keeps the quality corrections a small share of it.  Collecting them into a
separate stream instead over-weights them badly.

``activate_after_success_rate`` latches: upstream sets its flag once and never
clears it, so a later dip in success rate does not switch collection back off.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _buffer(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < 1.0
    ):
        raise ValueError(f"{name} must be a finite number >= 1.0")
    return float(value)


def _success_rate(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not 0.0 <= float(value) <= 1.0
    ):
        raise ValueError(f"{name} must be a number in [0, 1]")
    return float(value)


def validate_quality_improvement_config(cfg) -> None:
    """Reject a quality-improvement setup that cannot collect anything."""
    from omegaconf import OmegaConf

    use = OmegaConf.select(
        cfg, "online_evaluation.quality_improvement.use", default=False
    )
    if type(use) is not bool:
        raise ValueError("online_evaluation.quality_improvement.use must be a boolean")
    if not use:
        return
    if not OmegaConf.select(cfg, "online_evaluation.use", default=False):
        raise ValueError(
            "online_evaluation.quality_improvement.use requires "
            "online_evaluation.use, because it reuses those rollouts"
        )
    if not OmegaConf.select(
        cfg, "online_evaluation.dataset_aggregation", default=False
    ):
        raise ValueError(
            "online_evaluation.quality_improvement.use requires "
            "online_evaluation.dataset_aggregation, because the quality "
            "corrections are aggregated into the same dataset"
        )
    settings = OmegaConf.select(cfg, "online_evaluation.quality_improvement")
    QualityImprovementExpert(
        buffer=settings.buffer,
        period=settings.period,
        max_instances=settings.max_instances,
        activate_after_success_rate=settings.activate_after_success_rate,
    )


def quality_snapshots(
    model_makespan: int, expert_makespan: int, *, period: int, buffer: float
) -> list[tuple[int, int]]:
    """Return ``(step, max_episode_steps)`` for each state worth relabelling.

    Empty when the policy already matches the expert closely enough.  Each
    budget is the policy's own remaining step count divided by ``buffer``, so a
    correction can only terminate by being that much shorter.
    """
    if type(model_makespan) is not int or model_makespan < 0:
        raise ValueError("model_makespan must be a non-negative integer")
    if type(expert_makespan) is not int or expert_makespan <= 0:
        raise ValueError("expert_makespan must be a positive integer")

    if model_makespan < buffer * expert_makespan:
        return []

    snapshots: list[tuple[int, int]] = []
    for step in range(period, model_makespan, period):
        budget = int((model_makespan - step) / buffer)
        # A zero budget cannot produce a terminating correction, and upstream
        # would simply waste the solver call on it.
        if budget < 1:
            break
        snapshots.append((step, budget))
    return snapshots


@dataclass
class QualityImprovementExpert:
    """Track activation and the per-round expert-call budget."""

    buffer: float = 1.2
    period: int = 16
    max_instances: int = 30
    activate_after_success_rate: float = 0.8
    _active: bool = field(default=False, init=False)
    _instances_this_round: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.buffer = _buffer(self.buffer, "buffer")
        self.period = _positive_int(self.period, "period")
        self.max_instances = _positive_int(self.max_instances, "max_instances")
        self.activate_after_success_rate = _success_rate(
            self.activate_after_success_rate, "activate_after_success_rate"
        )

    @property
    def active(self) -> bool:
        return self._active

    def begin_round(
        self,
        previous_success_rate: float | None,
    ) -> bool:
        """Reset the budget and latch activation from the previous success rate."""
        self._instances_this_round = 0
        if self._active:
            return False
        if (
            previous_success_rate is not None
            and float(previous_success_rate) >= self.activate_after_success_rate
        ):
            self._active = True
            return True
        return False

    def wants_reference_solve(self) -> bool:
        """Whether this round may still spend expert calls on quality."""
        return self._active and self._instances_this_round < self.max_instances

    def snapshots_for(
        self, model_makespan: int, expert_makespan: int
    ) -> list[tuple[int, int]]:
        """Return the states to relabel, consuming one instance of budget."""
        if not self.wants_reference_solve():
            return []
        snapshots = quality_snapshots(
            model_makespan,
            expert_makespan,
            period=self.period,
            buffer=self.buffer,
        )
        if snapshots:
            # Upstream counts an instance the moment its gate passes, before
            # the expert has had a chance to succeed on any snapshot.
            self._instances_this_round += 1
        return snapshots
