"""Supervision policies for imitation-learning graph datasets."""

import pickle
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch_geometric.data import Data

from .dataset import discover_dataset, write_dataset_chunks
from .features import normalise_channels


def _validated_online_y(sample: Data) -> torch.Tensor:
    y = getattr(sample, "y", None)
    if not isinstance(y, torch.Tensor) or y.ndim != 1:
        raise ValueError("sample y must be a one-dimensional tensor")
    return y


def _validated_loss_mask(sample: Data, y: torch.Tensor) -> torch.Tensor:
    loss_mask = getattr(sample, "loss_mask", None)
    if not isinstance(loss_mask, torch.Tensor) or loss_mask.dtype != torch.bool:
        raise TypeError("loss_mask must be a boolean tensor")
    if loss_mask.ndim != 1 or loss_mask.shape != y.shape:
        raise ValueError("loss_mask must have the same one-dimensional shape as y")
    if not torch.any(loss_mask):
        raise ValueError("loss_mask selects no supervised labels")
    return loss_mask


def align_online_supervision(
    samples: Sequence[Data],
    *,
    masked_base: bool,
    target_vec_base: bool = False,
) -> list[Data]:
    """Normalize online expert samples to the base dataset's field schema.

    Batching requires every sample to carry the same keys, so a base dataset
    with ``target_vec`` needs one here too.
    """

    aligned = []
    for sample in samples:
        if getattr(sample, "legal_mask", None) is not None:
            raise ValueError(
                "legal_mask supervision is retired; use data without legal_mask"
            )
        y = _validated_online_y(sample)
        has_target_vec = hasattr(sample, "target_vec")
        if target_vec_base and not has_target_vec:
            raise ValueError("online sample is missing target_vec")
        if has_target_vec and not target_vec_base:
            normalized = sample.clone()
            del normalized.target_vec
        else:
            normalized = sample
        has_loss_mask = hasattr(sample, "loss_mask")
        if has_loss_mask:
            if not masked_base:
                raise ValueError(
                    "loss_mask is incompatible with an unmasked base dataset"
                )
            _validated_loss_mask(sample, y)
            if normalized is not sample:
                normalized.loss_mask = sample.loss_mask
        elif masked_base:
            if normalized is sample:
                normalized = sample.clone()
            normalized.loss_mask = torch.ones_like(y, dtype=torch.bool)
        aligned.append(normalized)
    return aligned


def supervised_label_count(sample: Data) -> int:
    """Return the number of labels selected for supervision in ``sample``."""

    y = _validated_online_y(sample)
    if hasattr(sample, "loss_mask"):
        return int(_validated_loss_mask(sample, y).sum())
    return int(y.numel())


def goal_stay_nodes(sample, *, obs_radius: int, feature_channels) -> torch.Tensor:
    """Return nodes whose expert action is stay while already at the goal."""

    channels = normalise_channels(feature_channels)
    if "goal" not in channels:
        raise ValueError("goal-stay supervision requires the goal feature channel")
    if sample.x.ndim != 4 or sample.y.ndim != 1:
        raise ValueError("x and y must be node feature and action tensors")
    if sample.x.size(0) != sample.y.numel():
        raise ValueError("x and y must describe the same number of nodes")
    if sample.x.size(1) != len(channels):
        raise ValueError("x channel count does not match feature_channels")
    fov_size = 2 * int(obs_radius) + 1
    if sample.x.shape[2:] != (fov_size, fov_size):
        raise ValueError("x field of view does not match obs_radius")

    goal_index = channels.index("goal")
    at_goal = sample.x[:, goal_index, obs_radius, obs_radius] > 0.5
    return at_goal & sample.y.eq(0)


def apply_goal_stay_loss_mask(
    sample,
    goal_stay_mask: torch.Tensor,
    *,
    keep_ratio: float,
    generator: torch.Generator,
):
    """Attach a boolean loss mask while retaining the complete graph and labels."""

    if not 0.0 <= keep_ratio <= 1.0:
        raise ValueError("keep_ratio must be in [0, 1]")
    if goal_stay_mask.dtype != torch.bool:
        raise TypeError("goal_stay_mask must be a boolean tensor")
    if goal_stay_mask.ndim != 1 or goal_stay_mask.shape != sample.y.shape:
        raise ValueError("goal_stay_mask must have the same shape as y")

    loss_mask = torch.ones_like(sample.y, dtype=torch.bool)
    draws = torch.rand(
        int(goal_stay_mask.sum()),
        generator=generator,
        device=goal_stay_mask.device,
    )
    loss_mask[goal_stay_mask] = draws < keep_ratio
    if not torch.any(loss_mask):
        first_goal_stay = torch.nonzero(goal_stay_mask, as_tuple=False).flatten()[0]
        loss_mask[first_goal_stay] = True
    sample.loss_mask = loss_mask
    return sample


@dataclass
class SupervisionCounts:
    """Running node-label counts for a masked graph dataset."""

    configurations: int = 0
    raw_labels: int = 0
    supervised_labels: int = 0
    goal_stay_labels: int = 0
    supervised_goal_stay_labels: int = 0

    def record(self, sample, goal_stay_mask: torch.Tensor) -> None:
        loss_mask = sample.loss_mask
        if loss_mask.dtype != torch.bool or loss_mask.shape != sample.y.shape:
            raise ValueError("loss_mask must be boolean and have the same shape as y")
        if goal_stay_mask.dtype != torch.bool or goal_stay_mask.shape != sample.y.shape:
            raise ValueError(
                "goal_stay_mask must be boolean and have the same shape as y"
            )
        self.configurations += 1
        self.raw_labels += int(sample.y.numel())
        self.supervised_labels += int(loss_mask.sum())
        self.goal_stay_labels += int(goal_stay_mask.sum())
        self.supervised_goal_stay_labels += int((loss_mask & goal_stay_mask).sum())

    @property
    def supervised_fraction(self) -> float:
        if self.raw_labels == 0:
            return 0.0
        return self.supervised_labels / self.raw_labels


def _iter_dataset_samples(files):
    for path in files:
        with open(path, "rb") as stream:
            chunk = pickle.load(stream)
        if not isinstance(chunk, list):
            raise ValueError(f"dataset chunk must contain a list: {path}")
        yield from chunk


def build_effective_dataset(
    base_dataset_dir,
    out_dir,
    *,
    keep_ratio: float,
    mask_seed: int = 42,
    chunk_size: int = 10000,
) -> dict:
    """Build a masked copy of a dataset without adding configurations."""

    if not 0.0 <= keep_ratio <= 1.0:
        raise ValueError("keep_ratio must be in [0, 1]")
    if not isinstance(mask_seed, int) or isinstance(mask_seed, bool):
        raise ValueError("mask_seed must be an integer")

    source = Path(base_dataset_dir).resolve()
    destination = Path(out_dir).resolve()
    if (
        source == destination
        or source.is_relative_to(destination)
        or destination.is_relative_to(source)
    ):
        raise ValueError("output dataset must not overlap the source dataset")

    base_files, base_meta = discover_dataset(base_dataset_dir)
    channels = base_meta["feature_channels"]
    if "goal" not in channels:
        raise ValueError("goal-stay supervision requires the goal feature channel")

    counts = SupervisionCounts()
    supervision = {}
    generator = torch.Generator().manual_seed(mask_seed)

    def samples():
        for sample in _iter_dataset_samples(base_files):
            goal_stay_mask = goal_stay_nodes(
                sample,
                obs_radius=base_meta["obs_radius"],
                feature_channels=channels,
            )
            apply_goal_stay_loss_mask(
                sample,
                goal_stay_mask,
                keep_ratio=keep_ratio,
                generator=generator,
            )
            counts.record(sample, goal_stay_mask)
            yield sample

        supervision.update(
            {
                "policy": "goal_stay_keep_ratio",
                "goal_stay_keep_ratio": float(keep_ratio),
                "mask_seed": mask_seed,
                "num_raw_labels": counts.raw_labels,
                "num_supervised_labels": counts.supervised_labels,
                "num_goal_stay_labels": counts.goal_stay_labels,
                "num_supervised_goal_stay_labels": counts.supervised_goal_stay_labels,
                "supervised_fraction": counts.supervised_fraction,
                "base_configurations": counts.configurations,
                "base_dataset_dir": str(Path(base_dataset_dir).resolve()),
            }
        )

    return write_dataset_chunks(
        samples(),
        out_dir=out_dir,
        obs_radius=base_meta["obs_radius"],
        communication_radius=base_meta["communication_radius"],
        feature_channels=channels,
        chunk_size=chunk_size,
        extra_metadata={"supervision": supervision},
        split_metadata=base_meta["split"],
    )
