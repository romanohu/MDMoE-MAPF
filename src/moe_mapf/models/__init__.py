"""Canonical neural MAPF policies and strict checkpoint reconstruction."""

from pathlib import Path

from .action_gat import ReCATPlanner
from .base import MAGATPlanner
from .losses import (
    moe_aux_loss,
    router_usage_stats,
    supervised_cross_entropy,
)
from .moe import EXPERT_LOGITS_KEY, ExpertMoEPlanner

MODEL_REGISTRY: dict[str, type] = {
    "magat": MAGATPlanner,
    "recat": ReCATPlanner,
    "moe": ExpertMoEPlanner,
}


def reconstruct_model(model_type: str, fpath: str | Path, device: str = "cpu", **kwargs):
    if model_type not in MODEL_REGISTRY:
        raise ValueError(f"unknown model {model_type!r}, valid: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[model_type].reconstruct(fpath=fpath, device=device, **kwargs)


__all__ = [
    "MAGATPlanner", "ReCATPlanner", "ExpertMoEPlanner",
    "reconstruct_model", "MODEL_REGISTRY",
    "moe_aux_loss", "router_usage_stats", "supervised_cross_entropy",
    "EXPERT_LOGITS_KEY",
]
