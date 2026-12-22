"""Attach frozen-expert logits to a dataset so router training can skip them.

A frozen expert pool produces the same logits for a configuration in every
epoch, yet ``ExpertMoEPlanner`` re-runs all of its experts on every step -- the
dominant cost of training a router, which is itself tiny.  This script makes
that pass once and writes a derived dataset whose chunks carry an
``expert_logits`` ``[num_nodes, num_experts, num_classes]`` tensor per
configuration.  Training on that dataset then updates only the router.

    uv run scripts/precompute_expert_logits.py \\
      dataset_dir=[outputs/imitation_learning_dataset/dense_maze_4f_3k_48-64] \\
      expert_model_paths=[outputs/train/expert-a/success_best.pt] \\
      expert_model_type=recat device=cuda
"""

import pickle
from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from loguru import logger

from moe_mapf.dataset import discover_dataset, write_dataset_chunks
from moe_mapf.hydra_run import register_hydra_run_id_resolver
from moe_mapf.models import MODEL_REGISTRY
from moe_mapf.models.moe import (
    EXPERT_LOGITS_KEY,
    _expert_sequence,
    _resolve_expert_model_types,
    _validate_expert_contract,
)


register_hydra_run_id_resolver()


def _load_experts(paths, model_type: str, device: str, model_types=None):
    paths = _expert_sequence(paths, "expert_model_paths")
    resolved = _resolve_expert_model_types(model_type, model_types, len(paths))
    experts = []
    for path, kind in zip(paths, resolved, strict=True):
        expert = MODEL_REGISTRY[kind].reconstruct(path, device=device)
        expert.eval()
        for parameter in expert.parameters():
            parameter.requires_grad = False
        experts.append(expert)
    _validate_expert_contract(experts)
    return experts


@torch.no_grad()
def _annotate(chunk, experts, device: str):
    """Return the chunk with per-configuration expert logits attached.

    ``Data.to`` moves tensors in place, so the experts run on a clone and the
    stored configuration stays on the CPU -- a chunk holding CUDA tensors
    cannot be unpickled by the forked dataloader workers that later read it.
    """
    for sample in chunk:
        if getattr(sample, "expert_calibrated_logits", None) is not None:
            raise ValueError("calibrated expert caches are no longer supported")
        moved = sample.clone().to(device)
        logits = torch.stack([expert(moved) for expert in experts], dim=1)
        setattr(sample, EXPERT_LOGITS_KEY, logits.detach().to("cpu"))
    return chunk


@hydra.main(
    config_path="conf",
    config_name="precompute_expert_logits",
    version_base=None,
)
def main(cfg):
    device = cfg.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("device=cuda requested but CUDA is not available")

    paths = _expert_sequence(cfg.expert_model_paths, "expert_model_paths")
    resolved_types = _resolve_expert_model_types(
        cfg.expert_model_type, cfg.get("expert_model_types"), len(paths),
    )
    experts = _load_experts(
        paths, cfg.expert_model_type, device, model_types=resolved_types,
    )
    logger.info(f"loaded {len(experts)} frozen expert(s): {resolved_types}")
    files, meta = discover_dataset(cfg.dataset_dir)
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    logger.info(f"annotating {len(files)} chunk file(s) into {out_dir}")

    chunk_size = int(cfg.chunk_size)
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    def annotated_samples():
        for fpath in files:
            with open(fpath, "rb") as stream:
                chunk = pickle.load(stream)
            yield from _annotate(chunk, experts, device)
            del chunk

    extra_metadata = {
        key: value
        for key, value in meta.items()
        if key not in {
            "schema_version", "obs_radius", "communication_radius",
            "feature_channels", "num_configurations", "chunk_size",
            "num_chunks", "num_instances", "split", "chunks",
        }
    }
    extra_metadata["expert_logits"] = {
            "key": EXPERT_LOGITS_KEY,
            "num_experts": len(experts),
            "expert_model_type": cfg.expert_model_type,
            "expert_model_types": resolved_types,
            "expert_model_paths": paths,
        }
    manifest = write_dataset_chunks(
        annotated_samples(), out_dir, meta["obs_radius"], meta["feature_channels"],
        chunk_size, communication_radius=meta["communication_radius"],
        split_metadata=meta["split"], extra_metadata=extra_metadata,
    )
    logger.info(
        f"done: {manifest['num_configurations']} configurations carry "
        f"{len(experts)} expert logits each"
    )


if __name__ == "__main__":
    main()
