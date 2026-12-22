"""Opt-in, streamed stage timings for native policy evaluation."""

import csv
import time
from contextlib import contextmanager

import torch


class InferenceTiming:
    stages = ("preprocessing", "forward", "postprocessing", "pibt_init", "pibt")

    def __init__(self, stream, *, device):
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("inference timing supports only CPU and CUDA devices")
        self.writer = csv.writer(stream)
        self.writer.writerow([
            "index", "step", "num_agents", "first_step",
            *[f"{stage}_sec" for stage in self.stages],
        ])
        self._overall = self._empty_totals()
        self._children = []
        self.begin_instance(0)

    def _empty_totals(self):
        return dict(steps=0, first_steps=0,
                    **{stage: 0.0 for stage in self.stages},
                    **{f"first_{stage}": 0.0 for stage in self.stages})

    def begin_instance(self, index):
        self.index = index
        self.step = 0
        self._instance = self._empty_totals()
        self._durations = dict.fromkeys(self.stages, 0.0)

    def _synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @contextmanager
    def measure(self, stage, *, synchronize=False):
        if synchronize:
            self._synchronize()
        started = time.perf_counter()
        self._children.append(0.0)
        try:
            yield
        finally:
            if synchronize:
                self._synchronize()
            elapsed = time.perf_counter() - started
            # PIBT initialization/core run inside action postprocessing. Record
            # exclusive time so those stages are not counted twice.
            self._durations[stage] += elapsed - self._children.pop()
            if self._children:
                self._children[-1] += elapsed

    def finish_step(self, num_agents):
        first = self.step == 0
        self.writer.writerow([
            self.index, self.step, num_agents, first,
            *[self._durations[stage] for stage in self.stages],
        ])
        for totals in (self._instance, self._overall):
            totals["steps"] += 1
            totals["first_steps"] += int(first)
            for stage, elapsed in self._durations.items():
                totals[stage] += elapsed
                if first:
                    totals[f"first_{stage}"] += elapsed
        self.step += 1
        self._durations = dict.fromkeys(self.stages, 0.0)

    def summary(self, *, overall=False):
        totals = self._overall if overall else self._instance
        steps = totals["steps"]
        steady = steps - totals["first_steps"]
        result = dict(timing_steps=steps, first_steps=totals["first_steps"],
                      steady_steps=steady)
        durations = {stage: totals[stage] for stage in self.stages}
        first = {stage: totals[f"first_{stage}"] for stage in self.stages}
        durations["inference"] = sum(durations.values())
        first["inference"] = sum(first.values())
        for stage, elapsed in durations.items():
            steady_elapsed = elapsed - first[stage]
            result[f"{stage}_sec"] = elapsed
            result[f"{stage}_mean_step_sec"] = elapsed / steps if steps else None
            result[f"first_{stage}_sec"] = first[stage]
            result[f"first_{stage}_mean_step_sec"] = (
                first[stage] / totals["first_steps"]
                if totals["first_steps"] else None
            )
            result[f"steady_{stage}_sec"] = steady_elapsed
            result[f"steady_{stage}_mean_step_sec"] = (
                steady_elapsed / steady if steady else None
            )
        return result
