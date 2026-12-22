"""Unified inference protocol for evaluating any MAPF policy.

Every planner exposes the same two methods used by the evaluation loop:

    reset_states(env=None)          # called once per episode
    act(observations) -> list[int]  # one integer action per agent
"""

from contextlib import nullcontext
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data

from .features import (
    DEFAULT_CHANNELS,
    get_cost_to_go_matrices,
    get_start_goal_distances,
    get_pyg_data_from_observations,
    resolve_communication_radius,
)
from .models import MODEL_REGISTRY
from .planners.pibt import PIBTRankingTrace, build_pibt_action_selector


@runtime_checkable
class Planner(Protocol):
    def reset_states(self, env=None) -> None: ...
    def act(self, observations) -> list[int]: ...


class NeuralPlanner:
    """Wrap a repository-native MAGAT, ReCAT, or MoE model."""

    def __init__(
        self,
        model,
        device: str = "cpu",
        sampling: str = "probabilistic",
        sampling_temperature: float = 1.0,
        obs_radius: int | None = None,
        communication_radius: float | None = None,
        feature_channels=None,
        collision_shielding: str = "pibt",
        seed: int = 0,
    ) -> None:
        self.model = model.to(device) if hasattr(model, "to") else model
        if hasattr(self.model, "eval"):
            self.model.eval()
        self.device = device
        self.sampling = sampling
        self.sampling_temperature = sampling_temperature
        # jit models do not expose python attributes, so allow explicit override
        self.obs_radius = obs_radius or int(getattr(model, "obs_radius", 5))
        self.communication_radius = resolve_communication_radius(
            self.obs_radius, communication_radius
        )
        self.feature_channels = tuple(
            feature_channels
            or getattr(model, "feature_channels", None)
            or DEFAULT_CHANNELS
        )
        self._cost_to_go_matrices = None
        self._cost_to_go_targets = None
        self._cost_to_go_obstacles = None
        self.inference_timing = None  # attached only by opt-in evaluation
        self._pibt_selector = build_pibt_action_selector(
            collision_shielding=collision_shielding,
            sampling=sampling,
            sampling_temperature=sampling_temperature,
            seed=seed,
        )

    def reset_states(self, env=None, pibt_sampling_seed: int | None = None) -> None:
        # Obstacles are static during a Pogema/MAPF episode.  Clearing this at
        # the protocol boundary keeps one BFS per agent per episode, while the
        # target signature below also supports goals changing mid-episode.
        self._cost_to_go_matrices = None
        self._cost_to_go_targets = None
        self._cost_to_go_obstacles = None
        if self._pibt_selector is not None:
            self._pibt_selector.reset(env, sampling_seed=pibt_sampling_seed)

    @torch.no_grad()
    def build_policy_graph(self, observations) -> Data:
        """Build the native policy graph while preserving episode feature caches."""
        cost_to_go_matrices = None
        if "cost_to_go" in self.feature_channels:
            targets = tuple(
                tuple(int(v) for v in obs["global_target_xy"]) for obs in observations
            )
            if self._cost_to_go_matrices is None or targets != self._cost_to_go_targets:
                self._cost_to_go_matrices = get_cost_to_go_matrices(observations)
                self._cost_to_go_targets = targets
                self._cost_to_go_obstacles = np.asarray(
                    observations[0]["global_obstacles"]
                ).copy()
            cost_to_go_matrices = self._cost_to_go_matrices
        data = get_pyg_data_from_observations(
            observations,
            obs_radius=self.obs_radius,
            communication_radius=self.communication_radius,
            cost_to_go_matrices=cost_to_go_matrices,
            feature_channels=self.feature_channels,
        ).to(self.device)
        return data

    def cached_distances(self, observations):
        """Read cached distances only for matching goals and obstacle maps."""
        if self._cost_to_go_matrices is None:
            return None
        try:
            targets = tuple(tuple(obs["global_target_xy"]) for obs in observations)
            if targets != self._cost_to_go_targets or not np.array_equal(
                observations[0]["global_obstacles"], self._cost_to_go_obstacles
            ):
                return None
            return get_start_goal_distances(observations, self._cost_to_go_matrices)
        except (KeyError, IndexError, TypeError, ValueError):
            # Cache lookup must not bypass the selector's strict input checks.
            return None

    @torch.no_grad()
    def select_actions(self, logits: torch.Tensor, observations, *, timing=None) -> list[int]:
        """Select executable actions from already-scaled logits."""

        if self._pibt_selector is not None:
            distances = (self.cached_distances(observations)
                         if self._pibt_selector.instance is None else None)
            return self._pibt_selector.select(
                logits, observations, initial_distances=distances, timing=timing
            )
        if self.sampling == "deterministic":
            return torch.argmax(logits, dim=-1).cpu().numpy().tolist()
        probs = F.softmax(logits / self.sampling_temperature, dim=-1).cpu()
        return torch.multinomial(probs, num_samples=1).squeeze(-1).numpy().tolist()

    @torch.no_grad()
    def select_actions_with_trace(
        self, logits: torch.Tensor, observations
    ) -> tuple[list[int], tuple[PIBTRankingTrace, ...]]:
        """Select PIBT actions and expose the inspected sampled-ranking prefix."""

        if self._pibt_selector is None:
            raise ValueError("trace selection requires PIBT collision shielding")
        distances = (self.cached_distances(observations)
                     if self._pibt_selector.instance is None else None)
        return self._pibt_selector.select_with_trace(
            logits, observations, initial_distances=distances
        )

    @torch.no_grad()
    def act(self, observations, *, router_usage_callback=None) -> list[int]:
        timing = self.inference_timing
        with timing.measure("preprocessing", synchronize=True) if timing else nullcontext():
            data = self.build_policy_graph(observations)
        with timing.measure("forward", synchronize=True) if timing else nullcontext():
            if router_usage_callback is None:
                logits = self.model(data)
            else:
                logits, aux = self.model(data, return_aux=True)
        with timing.measure("postprocessing") if timing else nullcontext():
            actions = self.select_actions(logits, observations, timing=timing)
        if timing is not None:
            timing.finish_step(len(observations))
        if router_usage_callback is not None:
            router_usage_callback(observations, actions, aux["gate"])
        return actions


def load_neural_model(
    fpath: str | Path,
    model_type: str = "magat",
    device: str = "cpu",
    **reconstruct_kwargs,
):
    """Load a saved model: a TorchScript ``*_jit.pt`` or a ``reconstruct``-able checkpoint."""
    fpath = str(fpath)
    if fpath.endswith("_jit.pt") or fpath.endswith(".jit"):
        return torch.jit.load(fpath, map_location=device)
    cls = MODEL_REGISTRY[model_type]
    return cls.reconstruct(fpath, device=device, **reconstruct_kwargs)


def build_planner(cfg: dict) -> Planner:
    """Build a planner from a config dict.

    ``cfg["type"]`` selects the family:
      * ``neural``    -- a repository-native MAGAT, ReCAT, or MoE checkpoint
      * ``hmagat``    -- an official proroklab/hmagat HMAGAT checkpoint
      * ``mapf_gpt``  -- a MAPF-GPT checkpoint (vendored wrapper)
      * ``lacam``     -- the LaCAM search wrapper
    """
    cfg = dict(cfg)
    kind = cfg.pop("type")
    if kind == "neural":
        reconstruct_kwargs = {}
        if cfg.get("feature_channels") is not None:
            reconstruct_kwargs["feature_channels"] = cfg["feature_channels"]
        # Explicit overrides must satisfy the canonical model constructor.
        if cfg.get("model_kwargs"):
            reconstruct_kwargs.update(dict(cfg["model_kwargs"]))
        model = load_neural_model(
            cfg["fpath"],
            model_type=cfg.get("model_type", "magat"),
            device=cfg.get("device", "cpu"),
            **reconstruct_kwargs,
        )
        return NeuralPlanner(
            model,
            device=cfg.get("device", "cpu"),
            sampling=cfg.get("sampling", "probabilistic"),
            sampling_temperature=cfg.get("sampling_temperature", 1.0),
            obs_radius=cfg.get("obs_radius"),
            communication_radius=cfg.get("communication_radius"),
            feature_channels=cfg.get("feature_channels"),
            collision_shielding=cfg.get("collision_shielding", "pibt"),
            seed=cfg.get("seed", 0),
        )
    if kind == "hmagat":
        from .planners.hmagat import HMAGATPlanner

        return HMAGATPlanner(**cfg)
    if kind == "mapf_gpt":
        from .planners.mapf_gpt import MAPFGPTPlanner

        return MAPFGPTPlanner(**cfg)
    if kind == "lacam":
        from .interfaces.lacam3.inference import LacamInference, LacamInferenceConfig

        return LacamInference(LacamInferenceConfig(**cfg))
    raise ValueError(f"unknown planner type {kind!r}")
