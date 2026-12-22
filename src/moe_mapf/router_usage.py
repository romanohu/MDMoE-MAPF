"""Optional streamed recording of native Router mixture weights during eval."""

import csv
from contextlib import contextmanager
from pathlib import Path

from .eval_results import instance_id_from_observations
from .inference import NeuralPlanner
from .models import ExpertMoEPlanner


class RouterUsagePlanner:
    """Planner wrapper that streams one row per agent decision.

    Gate columns follow the wrapped model's Expert-list ordering. The supplied
    stream is owned by :func:`record_router_usage` and rows are written as
    decisions occur rather than retained in memory.
    """

    def __init__(self, planner, stream):
        self.planner = planner
        self.obs_radius = planner.obs_radius
        self.num_experts = planner.model.num_experts
        self.writer = csv.writer(stream)
        self.writer.writerow([
            "index", "instance_id", "step", "agent_id", "action",
            *[f"gate_{k}" for k in range(self.num_experts)],
        ])
        self.index = None
        self.step = 0
        self.instance_id = None

    def begin_instance(self, index):
        """Set the results index and clear per-instance identity and step."""
        self.index = index
        self.step = 0
        self.instance_id = None

    def reset_states(self, env=None):
        """Reset the wrapped planner while retaining the current CSV index."""
        self.planner.reset_states(env=env)
        self.step = 0
        self.instance_id = None

    def act(self, observations):
        """Delegate inference and record the gate from that same model forward."""
        if self.index is None:
            raise ValueError("begin_instance must precede recorded rollout")
        return self.planner.act(observations, router_usage_callback=self._record)

    def cached_distances(self, observations):
        return self.planner.cached_distances(observations)

    def _record(self, observations, actions, gate):
        if gate.shape != (len(observations), self.num_experts) or len(actions) != len(observations):
            raise ValueError("Router gate/actions must match the observed agents and Experts")
        if self.instance_id is None:
            self.instance_id = instance_id_from_observations(observations)
        weights = gate.detach().cpu().tolist()
        for agent_id, (action, row) in enumerate(zip(actions, weights)):
            self.writer.writerow([
                self.index, self.instance_id, self.step, agent_id, action, *row,
            ])
        self.step += 1


@contextmanager
def record_router_usage(planner, path):
    """Validate a native eager Router planner, then own its CSV stream."""
    if (
        not isinstance(planner, NeuralPlanner)
        or not isinstance(planner.model, ExpertMoEPlanner)
        or planner.model.combine != "router"
    ):
        raise ValueError("record_router_usage requires a native eager Router ExpertMoEPlanner")
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        yield RouterUsagePlanner(planner, stream)
