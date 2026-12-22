"""Supervised batching, precision, losses, and epoch metrics."""

from contextlib import nullcontext

import torch
from hydra.utils import call
from tqdm import tqdm

from moe_mapf.dataset import discover_dataset, load_pyg_dataset
from moe_mapf.instance_split import partition_samples
from moe_mapf.models import moe_aux_loss, router_usage_stats, supervised_cross_entropy


_AMP_DTYPES = {
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}


def build_amp(cfg, device):
    """Build CUDA autocast settings and a matching gradient scaler."""
    amp_cfg = getattr(cfg, "amp", None)
    requested = bool(getattr(amp_cfg, "enabled", False))
    device_type = torch.device(str(device)).type
    dtype_name = str(getattr(amp_cfg, "dtype", "float16")).lower()
    if dtype_name not in _AMP_DTYPES:
        raise ValueError(
            f"amp.dtype must be one of {sorted(_AMP_DTYPES)}, got {dtype_name!r}"
        )
    dtype = _AMP_DTYPES[dtype_name]
    enabled = requested and device_type == "cuda"
    scaler_enabled = (
        enabled
        and dtype is torch.float16
        and bool(getattr(amp_cfg, "grad_scaler", True))
    )
    # GradScaler accepts a device type in current PyTorch.  Use a disabled CUDA
    # scaler for non-CUDA runs so the training loop can stay branch-free.
    scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    return {
        "device_type": device_type,
        "dtype": dtype,
        "enabled": enabled,
        "scaler": scaler,
    }


def autocast_context(amp):
    """Return the configured autocast context (or a no-op context)."""
    if not amp["enabled"]:
        return nullcontext()
    return torch.amp.autocast(
        device_type=amp["device_type"],
        dtype=amp["dtype"],
        enabled=True,
    )


def build_dataloader(loader_cfg, dataset, *, device, train: bool, streaming: bool):
    """Build one consistently tuned PyG loader for every training path.

    Validation never needs shuffling.  Streaming datasets own their file and
    within-chunk ordering, and cannot use more workers than chunk files.  The
    remaining normalization keeps Hydra overrides such as ``num_workers=0``
    valid without also requiring users to clear prefetch/persistent settings.
    """
    requested_workers = int(getattr(loader_cfg, "num_workers", 0))
    if requested_workers < 0:
        raise ValueError("dataloader.num_workers must be non-negative")
    workers = (
        min(requested_workers, len(dataset.files)) if streaming else requested_workers
    )
    pin_memory = bool(getattr(loader_cfg, "pin_memory", False)) and (
        torch.device(str(device)).type == "cuda"
    )
    prefetch_factor = getattr(loader_cfg, "prefetch_factor", None)
    prefetch_factor = int(prefetch_factor) if workers and prefetch_factor else None
    persistent_workers = (
        bool(getattr(loader_cfg, "persistent_workers", False)) and workers > 0
    )
    shuffle = bool(getattr(loader_cfg, "shuffle", False)) if train else False
    if streaming:
        shuffle = False

    return call(
        loader_cfg,
        dataset,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor,
        persistent_workers=persistent_workers,
    )


def supervision_recommendation(meta, configured_batch_size):
    """Describe adjusted-dataset settings without changing the run config."""

    supervision = meta.get("supervision")
    if supervision is None or "recommended_batch_size" not in supervision:
        return None
    recommended = int(supervision["recommended_batch_size"])
    configured = int(configured_batch_size)
    return {
        "supervised_fraction": float(supervision["supervised_fraction"]),
        "recommended_batch_size": recommended,
        "configured_batch_size": configured,
        "matches_recommendation": configured == recommended,
    }


class EpochMetricAccumulator:
    """Accumulate sample-weighted metrics without synchronising each batch."""

    def __init__(self) -> None:
        self.loss_sum = None
        self.correct_sum = None
        self.sample_count = 0
        self.all_correct_sum = None
        self.all_sample_count = 0
        self.has_loss_mask = False

    def update(self, logits, targets, loss, loss_mask=None) -> None:
        predictions = torch.argmax(logits.detach(), dim=1)
        all_count = int(targets.numel())
        if loss_mask is None:
            selected_predictions = predictions
            selected_targets = targets
        else:
            if loss_mask.dtype != torch.bool:
                raise TypeError("loss_mask must be a boolean tensor")
            if loss_mask.ndim != 1 or loss_mask.shape != targets.shape:
                raise ValueError(
                    "loss_mask must have the same one-dimensional shape as targets"
                )
            self.has_loss_mask = True
            selected_predictions = predictions[loss_mask]
            selected_targets = targets[loss_mask]
        count = int(selected_targets.numel())
        if count == 0:
            return
        batch_loss = loss.detach().float() * count
        batch_correct = (selected_predictions == selected_targets).sum()
        all_correct = (predictions == targets).sum()
        self.loss_sum = (
            batch_loss if self.loss_sum is None else self.loss_sum + batch_loss
        )
        self.correct_sum = (
            batch_correct
            if self.correct_sum is None
            else self.correct_sum + batch_correct
        )
        self.sample_count += count
        self.all_correct_sum = (
            all_correct
            if self.all_correct_sum is None
            else self.all_correct_sum + all_correct
        )
        self.all_sample_count += all_count

    def compute(self) -> tuple[float, float]:
        if self.sample_count == 0:
            return float("nan"), float("nan")
        values = torch.stack(
            (
                self.loss_sum / self.sample_count,
                self.correct_sum.float() / self.sample_count,
            )
        )
        # This is the only device-to-host synchronization for loss/accuracy in
        # an epoch.
        loss, accuracy = values.detach().cpu().tolist()
        return float(loss), float(accuracy)

    def compute_all_accuracy(self) -> float:
        if self.all_sample_count == 0:
            return float("nan")
        return float(
            (self.all_correct_sum.float() / self.all_sample_count).detach().cpu()
        )


def compute_loss(cfg, model, batch):
    """Return supervised logits, loss, and optional router statistics."""
    loss_mask = getattr(batch, "loss_mask", None)
    if cfg.mode.name == "router":
        logits, aux = model(batch, return_aux=True)
        loss = supervised_cross_entropy(logits, batch.y, loss_mask)
        loss = loss + moe_aux_loss(aux, **cfg.mode.aux_loss)
        return logits, loss, aux
    logits = model(batch)
    return logits, supervised_cross_entropy(logits, batch.y, loss_mask), None


def train_one_epoch(
    *,
    cfg,
    model,
    dataloader_train,
    optimizer,
    amp,
    performance_timer=None,
):
    """Train one epoch over the base data and aggregated online corrections."""
    model.train()
    base_metrics = EpochMetricAccumulator()
    router_prob_sum = None
    router_count = 0
    data_wait = (
        performance_timer.data_wait if performance_timer is not None else nullcontext
    )
    compute = (
        performance_timer.compute if performance_timer is not None else nullcontext
    )

    iterator = iter(tqdm(dataloader_train, desc="train", leave=False))
    num_batches = 0
    while True:
        with data_wait():
            try:
                batch = next(iterator)
            except StopIteration:
                break
        with compute():
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(amp):
                base_logits, base_loss, base_aux = compute_loss(
                    cfg, model, batch
                )
            amp["scaler"].scale(base_loss).backward()
            amp["scaler"].step(optimizer)
            amp["scaler"].update()
            base_metrics.update(
                base_logits,
                batch.y,
                base_loss,
                loss_mask=getattr(batch, "loss_mask", None),
            )
            if base_aux is not None:
                probs = base_aux["router_probs"].detach()
                prob_sum = probs.float().sum(dim=0)
                router_prob_sum = (
                    prob_sum if router_prob_sum is None else router_prob_sum + prob_sum
                )
                router_count += probs.size(0)
        num_batches += 1

    if performance_timer is not None:
        performance_timer.finish_train(
            batches=num_batches,
            agent_actions=base_metrics.sample_count,
        )

    base_loss, base_accuracy = base_metrics.compute()
    result = {
        "loss/train": base_loss,
        "acc/train": base_accuracy,
    }
    if base_metrics.has_loss_mask:
        result["acc/all_train"] = base_metrics.compute_all_accuracy()
    if router_count:
        result.update(
            router_usage_stats(
                {"router_probs": (router_prob_sum / router_count).unsqueeze(0).cpu()}
            )
        )
    return result


def load_training_datasets(cfg, online_samples):
    """Use the same saved parent membership for eager and streaming training."""
    if cfg.data.streaming:
        import pickle

        from moe_mapf.dataset import StreamingChunkDataset

        files, meta = discover_dataset(cfg.dataset_dir)
        counts = meta["split"]["num_configurations"]
        if not counts["train"] or not counts["val"]:
            raise ValueError("training requires nonempty train and validation partitions")
        assignments = meta["split"]["assignments"]
        training_ids, validation_ids = set(), set()
        sample = None
        # One bounded-memory pass also finds child identities in derived datasets.
        for path in files:
            with open(path, "rb") as stream:
                chunk = pickle.load(stream)
            if sample is None and chunk:
                sample = chunk[0]
            train_chunk, val_chunk = partition_samples(chunk, assignments)
            training_ids.update(graph.instance_id for graph in train_chunk)
            validation_ids.update(graph.instance_id for graph in val_chunk)
            del chunk, train_chunk, val_chunk
        train = StreamingChunkDataset(
            files, split_assignments=assignments,
            split="train", seed=cfg.seed, extra=online_samples,
        )
        val = StreamingChunkDataset(
            files, split_assignments=assignments, split="val", seed=cfg.seed,
        )
    else:
        samples, meta = load_pyg_dataset(cfg.dataset_dir, n_jobs=cfg.n_jobs)
        train, val = partition_samples(samples, meta["split"]["assignments"])
        if not train or not val:
            raise ValueError("training requires nonempty train and validation partitions")
        sample = samples[0]
        training_ids = {graph.instance_id for graph in train}
        validation_ids = {graph.instance_id for graph in val}
    return train, val, sample, meta, training_ids, validation_ids
