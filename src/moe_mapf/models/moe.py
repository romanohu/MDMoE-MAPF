"""Self-contained expert pools with soft MLP routing or a uniform mean."""

import math
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from numbers import Integral, Real
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from ..features import normalise_channels
from .base import SaveReconstructMixin
from .routers import MLPRouter

# Batch attribute holding precomputed frozen-expert logits, if present.
EXPERT_LOGITS_KEY = "expert_logits"
COMBINE_MODES = ("router", "mean")
ROUTER_TYPES = ("linear",)


def _expert_sequence(value, name: str) -> list:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a nonempty sequence")
    result = list(value)
    if not result:
        raise ValueError(f"{name} must not be empty")
    return result


def _resolve_expert_model_types(model_type, model_types, num_experts):
    from . import MODEL_REGISTRY

    if isinstance(num_experts, bool) or not isinstance(num_experts, Integral):
        raise TypeError("num_experts must be a positive integer")
    if num_experts <= 0:
        raise ValueError("num_experts must be positive")
    resolved = (
        [model_type] * num_experts
        if model_types is None
        else _expert_sequence(model_types, "expert_model_types")
    )
    if len(resolved) != num_experts:
        raise ValueError("expert_model_types must contain one type per expert")
    for index, name in enumerate(resolved):
        if not isinstance(name, str) or name not in MODEL_REGISTRY:
            raise ValueError(
                f"expert {index} has unknown expert_model_type {name!r}; "
                f"valid: {sorted(MODEL_REGISTRY)}"
            )
    return resolved


def _validate_expert_contract(experts):
    if not len(experts):
        raise ValueError("expert pool must not be empty")
    reference = None
    for index, expert in enumerate(experts):
        contract = {}
        for field in (
            "obs_radius",
            "feature_channels",
            "num_channels",
            "edge_dim",
            "num_classes",
        ):
            try:
                value = getattr(expert, field)
                if field == "feature_channels":
                    value = tuple(normalise_channels(value))
            except (AttributeError, TypeError, ValueError) as error:
                raise ValueError(f"expert {index} has invalid {field}") from error
            contract[field] = value
        if contract["num_channels"] != len(contract["feature_channels"]):
            raise ValueError(f"expert {index} has inconsistent num_channels")
        if reference is None:
            reference = contract
        else:
            for field, expected in reference.items():
                if contract[field] != expected:
                    raise ValueError(
                        f"expert {index} has incompatible {field}: "
                        f"{contract[field]!r} != {expected!r}"
                    )


def _validated_router_temperature(temperature) -> float:
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, Real)
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError("temperature must be finite and positive")
    return float(temperature)


def _data_value(data, key):
    if isinstance(data, dict):
        return data.get(key)
    return getattr(data, key, None)


class ExpertMoEPlanner(SaveReconstructMixin, nn.Module):
    """Full policies sharing an observation, graph, and action contract."""

    def __init__(
        self,
        expert_config: dict,
        num_experts: int = 2,
        combine: str = "router",
        freeze_experts: bool = False,
        temperature: float = 1.0,
        expert_model_paths: list[str] | None = None,
        expert_model_type: str = "magat",
        router_type: str = "linear",
        router_dim_hidden: int | None = None,
        router_num_layers: int | None = None,
        expert_model_types: list[str] | None = None,
        expert_configs: list[dict] | None = None,
        router_activation: str = "relu",
    ) -> None:
        super().__init__()
        if combine not in COMBINE_MODES:
            raise ValueError(f"combine must be one of {COMBINE_MODES}")
        if not isinstance(expert_config, Mapping):
            raise TypeError("expert_config must be a mapping")
        self.expert_config = dict(expert_config)
        self.expert_model_type = expert_model_type
        if router_type not in ROUTER_TYPES:
            raise ValueError(f"router_type must be one of {ROUTER_TYPES}")
        self.router_type = router_type
        self.router_dim_hidden = router_dim_hidden
        self.router_num_layers = router_num_layers
        self.router_activation = router_activation
        self.combine = combine
        self.freeze_experts = freeze_experts
        self.temperature = _validated_router_temperature(temperature)
        self.expert_model_paths = (
            None
            if expert_model_paths is None
            else _expert_sequence(expert_model_paths, "expert_model_paths")
        )
        if self.expert_model_paths is not None:
            for index, path in enumerate(self.expert_model_paths):
                if not isinstance(path, (str, Path)) or not str(path):
                    raise ValueError(
                        f"expert_model_paths[{index}] must be a nonempty path"
                    )
        if self.freeze_experts and not self.expert_model_paths:
            raise ValueError(
                "freeze_experts=True requires pretrained expert_model_paths; "
                "refusing to freeze randomly initialized experts"
            )

        # Imported here because moe_mapf.models re-exports this class, so the
        # registry cannot be imported at module scope.
        from . import MODEL_REGISTRY

        if self.expert_model_paths is not None:
            num_experts = len(self.expert_model_paths)
        self.expert_model_types = _resolve_expert_model_types(
            expert_model_type, expert_model_types, num_experts
        )
        if expert_configs is not None:
            if self.expert_model_paths is not None:
                raise ValueError(
                    "expert_model_paths and expert_configs cannot both be set"
                )
            configs = _expert_sequence(expert_configs, "expert_configs")
            if len(configs) != num_experts:
                raise ValueError("expert_configs must contain one config per expert")
            for index, config in enumerate(configs):
                if not isinstance(config, Mapping):
                    raise TypeError(f"expert_configs[{index}] must be a mapping")
            configs = [dict(config) for config in configs]
        elif self.expert_model_paths is None:
            if expert_model_types is not None:
                raise ValueError("path-free expert_model_types requires expert_configs")
            configs = [self.expert_config for _ in range(num_experts)]

        if self.expert_model_paths is not None:
            experts = [
                MODEL_REGISTRY[kind].reconstruct(path, device="cpu")
                for kind, path in zip(
                    self.expert_model_types, self.expert_model_paths, strict=True
                )
            ]
        else:
            experts = [
                MODEL_REGISTRY[kind](**config)
                for kind, config in zip(self.expert_model_types, configs, strict=True)
            ]
        _validate_expert_contract(experts)
        self.num_experts = num_experts
        self.experts = nn.ModuleList(experts)
        self.router = None
        if self.combine == "router":
            proto = experts[0]
            self.router = MLPRouter(
                num_channels=proto.num_channels,
                obs_radius=proto.obs_radius,
                num_experts=num_experts,
                dim_hidden=128 if router_dim_hidden is None else router_dim_hidden,
                num_layers=2 if router_num_layers is None else router_num_layers,
                activation=router_activation,
            )
        if self.freeze_experts:
            self._freeze_experts()

    # expose base-model fields the runtime/eval loop relies on
    @property
    def obs_radius(self) -> int:
        return self.experts[0].obs_radius

    @property
    def feature_channels(self) -> tuple[str, ...]:
        return self.experts[0].feature_channels

    def _freeze_experts(self) -> None:
        for expert in self.experts:
            for p in expert.parameters():
                p.requires_grad = False
            expert.eval()

    def load_state_dict(self, *args, **kwargs):
        result = super().load_state_dict(*args, **kwargs)
        if self.freeze_experts:
            self._freeze_experts()
        return result

    @classmethod
    def reconstruct(cls, fpath: Path | str, device: str = "cpu", **kwargs):
        """Rebuild a self-contained expert-pool checkpoint safely.

        Frozen-pool sidecars intentionally do not retain the original expert
        file paths because their weights are embedded in the pool checkpoint.
        Construct unfrozen placeholders, load those embedded weights, then
        restore the requested frozen state.
        """
        with open(f"{fpath}_hypra.yaml") as f:
            hypra = yaml.safe_load(f)
        init_kwargs = {**hypra, **kwargs}
        freeze_experts = bool(init_kwargs.get("freeze_experts", False))
        init_kwargs["freeze_experts"] = False
        model = cls(**init_kwargs)
        model.load_state_dict(torch.load(fpath, map_location=device, weights_only=True))
        model.freeze_experts = freeze_experts
        if freeze_experts:
            model._freeze_experts()
        model.to(device)
        return model

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_experts:
            for expert in self.experts:
                expert.eval()
        return self

    def _cached_expert_logits(self, data):
        """Return precomputed ``[N, E, C]`` expert logits carried by the batch.

        Frozen experts produce the same logits for a given configuration every
        epoch, so a one-off pass can attach them to the dataset and the pool
        then trains its router without touching the experts at all.  Only a
        frozen pool may use them -- trainable experts must be differentiated
        through.
        """
        if _data_value(data, "expert_calibrated_logits") is not None:
            raise ValueError("calibrated expert caches are no longer supported")
        if not self.freeze_experts:
            return None
        cached = _data_value(data, EXPERT_LOGITS_KEY)
        if cached is None:
            return None
        if cached.shape[1:] != (self.num_experts, self.experts[0].num_classes):
            raise ValueError(
                f"{EXPERT_LOGITS_KEY} must be [N, {self.num_experts}, "
                f"{self.experts[0].num_classes}], got {tuple(cached.shape)}"
            )
        return cached

    def forward(self, data, return_aux: bool = False, **_):
        expert_logits = self._cached_expert_logits(data)
        if expert_logits is None:
            with torch.no_grad() if self.freeze_experts else nullcontext():
                expert_logits = torch.stack(
                    [e(data) for e in self.experts], dim=1
                )  # [N, E, C]
        if self.freeze_experts:
            expert_logits = expert_logits.detach()

        if self.combine != "router":
            logits = expert_logits.mean(dim=1)
            return (logits, {}) if return_aux else logits

        router_logits = self.router(
            data,
            expert_logits=expert_logits,
            gate_temperature=self.temperature,
        )
        gate = F.softmax(router_logits / self.temperature, dim=-1)
        # Combine per-expert log-probabilities under the selected router gate.
        logits = (F.log_softmax(expert_logits, dim=-1) * gate.unsqueeze(-1)).sum(dim=1)
        if not return_aux:
            return logits
        return logits, {
            "router_logits": router_logits,
            "router_probs": gate,
            "gate": gate,
        }

    def hyperparameters(self) -> dict:
        return {
            "expert_config": self.experts[0].hyperparameters(),
            "expert_model_type": self.expert_model_type,
            "expert_model_types": list(self.expert_model_types),
            "expert_configs": [expert.hyperparameters() for expert in self.experts],
            "num_experts": self.num_experts,
            "combine": self.combine,
            "freeze_experts": self.freeze_experts,
            "router_type": self.router_type,
            "router_dim_hidden": self.router_dim_hidden,
            "router_num_layers": self.router_num_layers,
            "router_activation": self.router_activation,
            "temperature": self.temperature,
            # paths intentionally dropped: weights live in the checkpoint
            "expert_model_paths": None,
        }
