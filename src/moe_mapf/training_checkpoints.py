from __future__ import annotations

from pathlib import Path

import torch
from loguru import logger


def validate_save_last_n_epochs(save_last_n_epochs: object) -> int:
    if type(save_last_n_epochs) is not int or save_last_n_epochs < 0:
        raise ValueError("checkpoint.save_last_n_epochs must be a non-negative integer")
    return save_last_n_epochs


def should_save_epoch_weights(epoch, num_epochs, save_last_n_epochs):
    save_last_n_epochs = validate_save_last_n_epochs(save_last_n_epochs)
    return save_last_n_epochs > 0 and epoch > num_epochs - save_last_n_epochs


def _unwrapped_model(model):
    while hasattr(model, "_orig_mod"):
        model = model._orig_mod
    return model


def build_jit_trace_data(sample) -> dict[str, torch.Tensor]:
    """Copy the graph fields required to trace a model on CPU."""
    names = ["x", "edge_index", "edge_attr"]
    if getattr(sample, "target_vec", None) is not None:
        names.append("target_vec")
    return {name: sample[name].detach().clone().cpu() for name in names}


def save_checkpoint(model, checkpoint_path) -> None:
    """Save an unwrapped model checkpoint without tracing it."""
    raw_model = _unwrapped_model(model)
    raw_model.save(checkpoint_path)


def export_checkpoint_jit(model, checkpoint_path, jit_path, trace_data) -> None:
    """Export an existing best checkpoint as portable CPU TorchScript."""
    raw_model = _unwrapped_model(model)
    exported = type(raw_model).reconstruct(checkpoint_path, device="cpu").eval()
    cpu_trace_data = {
        key: value.detach().clone().cpu() for key, value in trace_data.items()
    }
    torch.jit.trace(exported, cpu_trace_data).save(str(jit_path))


def export_best_jits(model, log_dir: Path, trace_data) -> list[Path]:
    """Trace every available best checkpoint once after training."""
    exported = []
    for metric in ("loss", "acc", "success"):
        checkpoint_path = log_dir / f"{metric}_best.pt"
        if not checkpoint_path.is_file():
            continue
        jit_path = log_dir / f"{metric}_best_jit.pt"
        export_checkpoint_jit(model, checkpoint_path, jit_path, trace_data)
        exported.append(jit_path)
        logger.info(f"exported {jit_path}")
    return exported
