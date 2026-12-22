from __future__ import annotations

import inspect
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

import torch
from hydra.utils import call

Policy = Literal["auto"] | bool


@dataclass(frozen=True)
class PerformanceRequest:
    cudnn_benchmark: bool
    channels_last: Policy
    cuda_prefetch: bool
    fused_optimizer: Policy
    compile_dynamic_graphs: bool
    timing: bool


@dataclass(frozen=True)
class ResolvedPerformance:
    device: torch.device
    cudnn_benchmark: bool
    channels_last: bool
    cuda_prefetch: bool
    fused_optimizer: bool
    compile_dynamic_graphs: bool
    timing: bool


class EpochPerformanceTimer:
    """Collect optional, phase-scoped training performance measurements."""

    _PHASE_KEYS = {
        "train": "performance/train_elapsed_sec",
        "val": "performance/val_elapsed_sec",
        "online_eval": "performance/online_eval_elapsed_sec",
        "checkpoint": "performance/checkpoint_elapsed_sec",
    }

    def __init__(
        self,
        settings: ResolvedPerformance,
        *,
        clock=time.perf_counter,
        event_factory=None,
        synchronize=None,
    ):
        self.settings = settings
        self.clock = clock
        self.event_factory = event_factory or (
            lambda: torch.cuda.Event(enable_timing=True)
        )
        self.synchronize = synchronize or torch.cuda.synchronize
        self.pending_events = deque()
        self.begin_epoch()

    def begin_epoch(self):
        self.metrics = {}
        self.epoch_started = self.clock()
        self.data_wait_seconds = 0.0
        self.compute_seconds = 0.0
        self.train_counts = None

    @contextmanager
    def phase(self, name):
        if not self.settings.timing:
            yield
            return
        started = self.clock()
        try:
            yield
        finally:
            if self.settings.device.type == "cuda":
                self.synchronize(self.settings.device)
                if name == "train":
                    self._drain_events(assume_complete=True)
            key = self._PHASE_KEYS[name]
            self.metrics[key] = self.metrics.get(key, 0.0) + (self.clock() - started)
            if name == "train":
                self.metrics["performance/train_compute_sec"] = self.compute_seconds
                self._derive_train_throughput()

    @contextmanager
    def data_wait(self):
        if not self.settings.timing:
            yield
            return
        started = self.clock()
        try:
            yield
        finally:
            self.data_wait_seconds += self.clock() - started

    @contextmanager
    def compute(self):
        if not self.settings.timing:
            yield
            return
        if self.settings.device.type != "cuda":
            started = self.clock()
            try:
                yield
            finally:
                self.compute_seconds += self.clock() - started
            return
        start = self.event_factory()
        end = self.event_factory()
        start.record()
        try:
            yield
        finally:
            end.record()
            self.pending_events.append((start, end))
            self._drain_events(assume_complete=False)

    def _drain_events(self, *, assume_complete):
        while self.pending_events:
            start, end = self.pending_events[0]
            if not assume_complete and not end.query():
                break
            self.pending_events.popleft()
            self.compute_seconds += start.elapsed_time(end) / 1000.0

    def finish_train(self, *, batches, agent_actions):
        if not self.settings.timing:
            return
        self.train_counts = (int(batches), int(agent_actions))
        self.metrics["performance/data_wait_sec"] = self.data_wait_seconds
        self.metrics["performance/train_compute_sec"] = self.compute_seconds
        self._derive_train_throughput()

    def _derive_train_throughput(self):
        elapsed = self.metrics.get("performance/train_elapsed_sec")
        if self.train_counts is None or not elapsed or elapsed <= 0.0:
            return
        batches, actions = self.train_counts
        self.metrics["performance/train_batches_per_sec"] = batches / elapsed
        self.metrics["performance/train_agent_actions_per_sec"] = actions / elapsed

    def finish_epoch(self):
        if not self.settings.timing:
            return {}
        self.metrics["performance/epoch_total_elapsed_sec"] = (
            self.clock() - self.epoch_started
        )
        return dict(self.metrics)


def mark_batch_dynamic(batch) -> None:
    """Annotate only the variable-size dimensions of a PyG batch."""
    dimensions = (
        ("x", 0),
        ("target_vec", 0),
        ("edge_index", 1),
        ("edge_attr", 0),
        ("batch", 0),
        ("ptr", 0),
    )
    for name, dimension in dimensions:
        value = getattr(batch, name, None)
        if isinstance(value, torch.Tensor) and value.ndim > dimension:
            torch._dynamo.maybe_mark_dynamic(value, dimension)


class BatchPreparer:
    """Move one PyG batch and apply the resolved batch-local optimizations."""

    def __init__(self, settings: ResolvedPerformance, *, non_blocking: bool):
        self.settings = settings
        self.non_blocking = non_blocking

    def __call__(self, batch):
        batch = batch.to(self.settings.device, non_blocking=self.non_blocking)
        x = getattr(batch, "x", None)
        if self.settings.channels_last and isinstance(x, torch.Tensor) and x.ndim == 4:
            batch.x = x.contiguous(memory_format=torch.channels_last)
        if self.settings.compile_dynamic_graphs:
            mark_batch_dynamic(batch)
        return batch


class PreparedDataLoader:
    """Delegate a PyG loader while yielding batches prepared for training."""

    def __init__(self, loader, preparer: BatchPreparer, *, prefetch: bool):
        self.loader = loader
        self.preparer = preparer
        self.prefetch = prefetch

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        if not self.prefetch:
            for batch in self.loader:
                yield self.preparer(batch)
            return
        yield from self._cuda_iterator()

    def _cuda_iterator(self):
        source = iter(self.loader)
        stream = torch.cuda.Stream(device=self.preparer.settings.device)
        try:
            raw = next(source)
        except StopIteration:
            return
        with torch.cuda.stream(stream):
            next_batch = self.preparer(raw)

        while True:
            current_stream = torch.cuda.current_stream(
                device=self.preparer.settings.device
            )
            current_stream.wait_stream(stream)
            batch = next_batch
            record_stream = getattr(batch, "record_stream", None)
            if callable(record_stream):
                record_stream(current_stream)
            try:
                raw = next(source)
            except StopIteration:
                yield batch
                return
            with torch.cuda.stream(stream):
                next_batch = self.preparer(raw)
            yield batch


def prepare_dataloader(loader, settings: ResolvedPerformance) -> PreparedDataLoader:
    """Wrap a raw PyG loader exactly once after performance is resolved."""
    preparer = BatchPreparer(
        settings,
        non_blocking=(
            settings.device.type == "cuda"
            and bool(getattr(loader, "pin_memory", False))
        ),
    )
    return PreparedDataLoader(
        loader,
        preparer,
        prefetch=settings.cuda_prefetch and settings.device.type == "cuda",
    )


def _policy(value, path: str) -> Policy:
    if type(value) is bool:
        return value
    if isinstance(value, str) and value.strip().lower() == "auto":
        return "auto"
    raise ValueError(f"{path} must be auto, true, or false")


def _boolean(value, path: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{path} must be a boolean")
    return value


def _required(cfg, name: str):
    if name not in cfg:
        raise ValueError(f"performance.{name} is required")
    return cfg[name]


def validate_performance_config(cfg) -> PerformanceRequest:
    return PerformanceRequest(
        cudnn_benchmark=_boolean(
            _required(cfg, "cudnn_benchmark"),
            "performance.cudnn_benchmark",
        ),
        channels_last=_policy(
            _required(cfg, "channels_last"), "performance.channels_last"
        ),
        cuda_prefetch=_boolean(
            _required(cfg, "cuda_prefetch"),
            "performance.cuda_prefetch",
        ),
        fused_optimizer=_policy(
            _required(cfg, "fused_optimizer"), "performance.fused_optimizer"
        ),
        compile_dynamic_graphs=_boolean(
            _required(cfg, "compile_dynamic_graphs"),
            "performance.compile_dynamic_graphs",
        ),
        timing=_boolean(_required(cfg, "timing"), "performance.timing"),
    )


def _unwrapped(model):
    while hasattr(model, "_orig_mod"):
        model = model._orig_mod
    return model


def _channels_last_eligible(model) -> bool:
    from moe_mapf.models import MAGATPlanner

    model = _unwrapped(model)
    return isinstance(model, MAGATPlanner)


def _resolve_policy(policy: Policy, *, supported: bool, auto_enabled: bool) -> bool:
    if policy is False or not supported:
        return False
    if policy is True:
        return True
    return auto_enabled


def _adamw_supports_fused() -> bool:
    """Return whether this installed AdamW API accepts the fused policy."""
    return "fused" in inspect.signature(torch.optim.AdamW.__init__).parameters


def resolve_performance(
    request: PerformanceRequest,
    *,
    device,
    model,
    optimizer_target: str,
    pin_memory: bool,
    compile_enabled: bool,
) -> ResolvedPerformance:
    device = torch.device(str(device))
    cuda = device.type == "cuda"
    channels_last_supported = _channels_last_eligible(model)
    return ResolvedPerformance(
        device=device,
        cudnn_benchmark=request.cudnn_benchmark and cuda,
        channels_last=_resolve_policy(
            request.channels_last,
            supported=channels_last_supported,
            auto_enabled=cuda,
        ),
        cuda_prefetch=request.cuda_prefetch and cuda and pin_memory,
        fused_optimizer=_resolve_policy(
            request.fused_optimizer,
            supported=(
                cuda
                and optimizer_target == "torch.optim.AdamW"
                and _adamw_supports_fused()
            ),
            auto_enabled=cuda,
        ),
        compile_dynamic_graphs=(request.compile_dynamic_graphs and compile_enabled),
        timing=request.timing,
    )


def configure_backend(settings: ResolvedPerformance) -> None:
    if settings.device.type != "cuda":
        return
    torch.backends.cudnn.benchmark = settings.cudnn_benchmark
    torch.backends.cudnn.deterministic = not settings.cudnn_benchmark


def configure_model(model, settings: ResolvedPerformance):
    if settings.channels_last and _channels_last_eligible(model):
        model.to(memory_format=torch.channels_last)
    return model


def build_optimizer(optimizer_cfg, parameters, settings: ResolvedPerformance):
    kwargs = {"fused": True} if settings.fused_optimizer else {}
    return call(optimizer_cfg, parameters, **kwargs)
