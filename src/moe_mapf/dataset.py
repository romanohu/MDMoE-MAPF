"""Imitation-learning dataset: chunked writing and multi-path loading.

The conversion step can split a large set of configurations into fixed-size
chunk files (e.g. 10k configurations each), so that huge datasets do not
live in a single unwieldy pickle.  Training then transparently loads one or
several dataset roots and concatenates them.

Layout written by :func:`write_dataset_chunks`::

    <out_dir>/
        meta.yaml                 # strict, versioned chunk manifest
        chunk_00000.pkl
        chunk_00001.pkl
        ...

The manifest is the source of truth.  A dataset root, an ancestor containing
several dataset roots, one registered chunk file, or a list of those paths all
resolve through the same manifest-based discovery path.  Metadata-free legacy
pickle folders are rejected instead of being guessed.
"""

import pickle
import math
from collections import Counter
from pathlib import Path
from collections.abc import Mapping

import torch
import yaml
from loguru import logger
from torch.utils.data import IterableDataset

from .features import (
    DEFAULT_CHANNELS,
    normalise_channels,
    resolve_communication_radius,
)
from .instance_split import make_split_metadata

META_FILENAME = "meta.yaml"
DATASET_SCHEMA_VERSION = 2


def write_dataset_chunks(
    data_iter,
    out_dir: Path | str,
    obs_radius: int,
    feature_channels=DEFAULT_CHANNELS,
    chunk_size: int = 10000,
    prefix: str = "chunk",
    extra_metadata: Mapping | None = None,
    communication_radius: float | None = None,
    *,
    split_seed: int = 42,
    val_fraction: float = 0.2,
    split_metadata: Mapping | None = None,
) -> dict:
    """Stream ``data_iter`` (an iterable of PyG ``Data``) into chunk files.

    Returns the metadata dict describing the written dataset.
    """
    out_dir = Path(out_dir)
    resolved_radius = resolve_communication_radius(obs_radius, communication_radius)
    out_dir.mkdir(parents=True, exist_ok=True)
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if (
        (out_dir / META_FILENAME).exists()
        or any(out_dir.glob(f"{prefix}_*"))
        or any(out_dir.rglob("*.pkl"))
    ):
        raise FileExistsError(
            f"refusing to overwrite an existing chunk dataset at {out_dir}"
        )
    feature_channels = list(normalise_channels(feature_channels))
    extra_metadata = {} if extra_metadata is None else extra_metadata
    if not isinstance(extra_metadata, Mapping):
        raise TypeError("extra_metadata must be a mapping")
    core_metadata_keys = {
        "schema_version",
        "obs_radius",
        "communication_radius",
        "feature_channels",
        "num_configurations",
        "chunk_size",
        "num_chunks",
        "num_instances",
        "split",
        "chunks",
    }
    overlap = core_metadata_keys & set(extra_metadata)
    if overlap:
        raise ValueError(
            f"extra_metadata cannot replace dataset metadata keys: {sorted(overlap)}"
        )

    buffer, chunk_idx, total, chunks = [], 0, 0, []
    total_counts = Counter()

    def flush():
        nonlocal buffer, chunk_idx
        if not buffer:
            return
        chunk_path = out_dir / f"{prefix}_{chunk_idx:05d}.pkl"
        with open(chunk_path, "wb") as f:
            pickle.dump(buffer, f)
        counts = Counter(item.parent_instance_id for item in buffer)
        chunks.append(
            {
                "path": chunk_path.relative_to(out_dir).as_posix(),
                "num_configurations": len(buffer),
                "instance_counts": dict(counts),
            }
        )
        logger.info(f"wrote {len(buffer)} configurations to {chunk_path}")
        chunk_idx += 1
        buffer = []

    for item in data_iter:
        for attribute in ("instance_id", "parent_instance_id"):
            value = getattr(item, attribute, None)
            if not isinstance(value, str) or not value:
                raise ValueError(f"graph {attribute} must be a non-empty string")
        buffer.append(item)
        total_counts[item.parent_instance_id] += 1
        total += 1
        if len(buffer) >= chunk_size:
            flush()
    flush()

    split = make_split_metadata(
        total_counts,
        seed=split_seed,
        val_fraction=val_fraction,
        inherited=split_metadata,
    )
    meta = {
        "schema_version": DATASET_SCHEMA_VERSION,
        "obs_radius": int(obs_radius),
        "communication_radius": resolved_radius,
        "feature_channels": feature_channels,
        "num_configurations": int(total),
        "chunk_size": int(chunk_size),
        "num_chunks": chunk_idx,
        "num_instances": len(total_counts),
        "split": split,
        "chunks": chunks,
    }
    meta.update(dict(extra_metadata))
    with open(out_dir / META_FILENAME, "w") as f:
        yaml.safe_dump(meta, f)
    logger.info(f"wrote {total} configurations in {chunk_idx} chunk(s) to {out_dir}")
    return meta


def resolve_dataset_dirs(dataset_dir) -> list[Path]:
    """Accept a single path or a list of paths and return a list of Paths."""
    if dataset_dir is None:
        raise ValueError("dataset_dir must be provided")
    if isinstance(dataset_dir, (str, Path)):
        return [Path(dataset_dir)]
    return [Path(d) for d in dataset_dir]


def _manifest_error(meta_path: Path, message: str) -> ValueError:
    return ValueError(f"invalid dataset manifest {meta_path}: {message}")


def _validate_instance_counts(meta_path: Path, value, label: str) -> dict[str, int]:
    if not isinstance(value, Mapping):
        raise _manifest_error(meta_path, f"{label} must be a mapping")
    result = {}
    for key, count in value.items():
        if not isinstance(key, str) or not key:
            raise _manifest_error(meta_path, f"{label} keys must be non-empty strings")
        if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
            raise _manifest_error(meta_path, f"{label}[{key!r}] must be a positive integer")
        result[key] = count
    return result


def _validate_split_metadata(meta_path: Path, split, instance_counts) -> dict:
    if not isinstance(split, Mapping):
        raise _manifest_error(meta_path, "split must be a mapping")
    required = {
        "seed", "val_fraction", "assignments", "num_instances", "num_configurations"
    }
    if set(split) != required:
        raise _manifest_error(meta_path, f"split must contain {sorted(required)}")
    assignments = split["assignments"]
    if not isinstance(assignments, Mapping) or set(assignments) != set(instance_counts):
        raise _manifest_error(meta_path, "split assignments must match represented instances")
    for key, partition in assignments.items():
        if partition not in {"train", "val"}:
            raise _manifest_error(meta_path, f"invalid assignment for {key}: {partition!r}")
    seed = split["seed"]
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
        raise _manifest_error(meta_path, "split.seed must be an integer or null")
    fraction = split["val_fraction"]
    if fraction is not None and (
        isinstance(fraction, bool)
        or not isinstance(fraction, (int, float))
        or not math.isfinite(fraction)
        or not 0 < fraction < 1
    ):
        raise _manifest_error(meta_path, "split.val_fraction must be between 0 and 1 or null")
    expected = make_split_metadata(
        instance_counts,
        inherited={
            "seed": seed,
            "val_fraction": fraction,
            "assignments": assignments,
        },
    )
    if dict(split["num_instances"]) != expected["num_instances"]:
        raise _manifest_error(meta_path, "split.num_instances does not match assignments")
    if dict(split["num_configurations"]) != expected["num_configurations"]:
        raise _manifest_error(meta_path, "split.num_configurations does not match chunks")
    return expected


def _validate_supervision_metadata(meta_path: Path, supervision) -> dict:
    if not isinstance(supervision, Mapping):
        raise _manifest_error(meta_path, "supervision must be a mapping")
    policy = supervision.get("policy")
    if policy != "goal_stay_keep_ratio":
        raise _manifest_error(meta_path, "unsupported supervision policy")
    required = {
        "goal_stay_keep_ratio",
        "mask_seed",
        "num_raw_labels",
        "num_supervised_labels",
        "num_goal_stay_labels",
        "num_supervised_goal_stay_labels",
        "supervised_fraction",
        "base_configurations",
        "base_dataset_dir",
    }
    missing = sorted(required - set(supervision))
    if missing:
        raise _manifest_error(meta_path, f"supervision missing keys {missing}")

    def integer(key, *, positive=False):
        value = supervision[key]
        valid = isinstance(value, int) and not isinstance(value, bool)
        valid = valid and (value > 0 if positive else value >= 0)
        if not valid:
            qualifier = "positive" if positive else "non-negative"
            raise _manifest_error(
                meta_path, f"supervision.{key} must be a {qualifier} integer"
            )
        return value

    def _is_unit_interval(value):
        return (
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(value)
            and 0.0 <= value <= 1.0
        )

    mask_seed = supervision["mask_seed"]
    if not isinstance(mask_seed, int) or isinstance(mask_seed, bool):
        raise _manifest_error(meta_path, "supervision.mask_seed must be an integer")
    raw = integer("num_raw_labels", positive=True)
    supervised = integer("num_supervised_labels", positive=True)
    goal_stay = integer("num_goal_stay_labels")
    supervised_goal_stay = integer("num_supervised_goal_stay_labels")
    integer("base_configurations", positive=True)
    target = (
        integer("target_supervised_labels", positive=True)
        if "target_supervised_labels" in supervision
        else None
    )
    if "additional_configurations" in supervision:
        integer("additional_configurations")
    if "additional_num_instances" in supervision:
        integer("additional_num_instances", positive=True)
    if "reference_batch_size" in supervision:
        integer("reference_batch_size", positive=True)
    if "recommended_batch_size" in supervision:
        integer("recommended_batch_size", positive=True)
    if not supervised <= raw:
        raise _manifest_error(
            meta_path,
            "supervision label counts must satisfy supervised <= raw",
        )
    if target is not None and target > supervised:
        raise _manifest_error(
            meta_path,
            "supervision label counts must satisfy target <= supervised",
        )
    if (
        not supervised_goal_stay <= goal_stay <= raw
        or supervised_goal_stay > supervised
    ):
        raise _manifest_error(meta_path, "invalid supervision goal-stay counts")
    if not _is_unit_interval(supervision["goal_stay_keep_ratio"]):
        raise _manifest_error(
            meta_path, "supervision.goal_stay_keep_ratio must be in [0, 1]"
        )
    fraction = supervision["supervised_fraction"]
    if (
        isinstance(fraction, bool)
        or not isinstance(fraction, (int, float))
        or not math.isfinite(fraction)
        or not 0.0 < fraction <= 1.0
        or not math.isclose(fraction, supervised / raw, rel_tol=1e-12)
    ):
        raise _manifest_error(meta_path, "invalid supervision.supervised_fraction")
    for key in ("base_dataset_dir", "additional_dataset_dir"):
        if key not in supervision:
            continue
        if not isinstance(supervision[key], str) or not supervision[key]:
            raise _manifest_error(meta_path, f"supervision.{key} must be a string")
    return dict(supervision)


def _read_manifest(meta_path: Path) -> dict:
    with open(meta_path) as f:
        meta = yaml.safe_load(f)
    if not isinstance(meta, dict):
        raise _manifest_error(meta_path, "expected a mapping")
    if "legal_actions" in meta:
        raise _manifest_error(meta_path, "legal-action supervision is retired")
    if meta.get("schema_version") != DATASET_SCHEMA_VERSION:
        raise _manifest_error(
            meta_path,
            f"schema_version must be {DATASET_SCHEMA_VERSION}; reconvert the dataset",
        )

    required = {
        "obs_radius",
        "feature_channels",
        "num_configurations",
        "num_instances",
        "split",
        "num_chunks",
        "chunks",
    }
    missing = sorted(required - meta.keys())
    if missing:
        raise _manifest_error(meta_path, f"missing keys {missing}")

    def nonnegative_int(key, *, positive=False):
        value = meta[key]
        valid = isinstance(value, int) and not isinstance(value, bool)
        valid = valid and (value > 0 if positive else value >= 0)
        if not valid:
            qualifier = "positive" if positive else "non-negative"
            raise _manifest_error(meta_path, f"{key} must be a {qualifier} integer")
        return value

    obs_radius = nonnegative_int("obs_radius", positive=True)
    try:
        communication_radius = resolve_communication_radius(
            obs_radius, meta.get("communication_radius")
        )
    except ValueError as exc:
        raise _manifest_error(meta_path, str(exc)) from exc
    num_configurations = nonnegative_int("num_configurations")
    num_chunks = nonnegative_int("num_chunks")
    num_instances = nonnegative_int("num_instances", positive=True)
    try:
        feature_channels = list(normalise_channels(meta["feature_channels"]))
    except (TypeError, ValueError) as exc:
        raise _manifest_error(meta_path, str(exc)) from exc

    if not isinstance(meta["chunks"], list):
        raise _manifest_error(meta_path, "chunks must be a list")
    root = meta_path.parent.resolve()
    chunk_counts = {}
    chunk_instance_counts = {}
    total_instance_counts = Counter()
    for index, entry in enumerate(meta["chunks"]):
        if not isinstance(entry, dict) or set(entry) != {
            "path",
            "num_configurations",
            "instance_counts",
        }:
            raise _manifest_error(
                meta_path,
                f"chunks[{index}] must contain path, num_configurations, and instance_counts",
            )
        if not isinstance(entry["path"], str):
            raise _manifest_error(meta_path, f"chunks[{index}].path must be a string")
        relpath = Path(entry["path"])
        if relpath.is_absolute() or ".." in relpath.parts:
            raise _manifest_error(meta_path, f"unsafe chunk path {relpath}")
        count = entry["num_configurations"]
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise _manifest_error(
                meta_path,
                f"chunks[{index}].num_configurations must be non-negative",
            )
        chunk_path = (root / relpath).resolve()
        if not chunk_path.is_relative_to(root):
            raise _manifest_error(
                meta_path, f"chunk path escapes dataset root: {relpath}"
            )
        if chunk_path in chunk_counts:
            raise _manifest_error(meta_path, f"duplicate chunk path {relpath}")
        if not chunk_path.is_file():
            raise _manifest_error(meta_path, f"missing chunk file {relpath}")
        instance_counts = _validate_instance_counts(
            meta_path, entry["instance_counts"], f"chunks[{index}].instance_counts"
        )
        if sum(instance_counts.values()) != count:
            raise _manifest_error(
                meta_path, f"chunks[{index}].instance_counts does not sum to num_configurations"
            )
        chunk_counts[chunk_path] = count
        chunk_instance_counts[chunk_path] = instance_counts
        total_instance_counts.update(instance_counts)

    if len(chunk_counts) != num_chunks:
        raise _manifest_error(
            meta_path,
            f"num_chunks={num_chunks}, but manifest lists {len(chunk_counts)}",
        )
    listed_total = sum(chunk_counts.values())
    if listed_total != num_configurations:
        raise _manifest_error(
            meta_path,
            f"num_configurations={num_configurations}, but chunks sum to {listed_total}",
        )
    if len(total_instance_counts) != num_instances:
        raise _manifest_error(meta_path, "num_instances does not match chunk identities")
    split = _validate_split_metadata(meta_path, meta["split"], total_instance_counts)
    result = {
        "path": meta_path.resolve(),
        "obs_radius": obs_radius,
        "communication_radius": communication_radius,
        "feature_channels": feature_channels,
        "num_configurations": num_configurations,
        "num_chunks": num_chunks,
        "chunk_counts": chunk_counts,
        "chunk_instance_counts": chunk_instance_counts,
        "split": split,
    }
    result["num_instances"] = num_instances
    if "supervision" in meta:
        result["supervision"] = _validate_supervision_metadata(
            meta_path, meta["supervision"]
        )
    return result


def discover_dataset(dirs) -> tuple[list[Path], dict]:
    """Resolve files and merged metadata from dataset roots or chunk files.

    Every pickle must be registered by its nearest ancestor manifest.  This
    makes nested multi-dataset parents strict without relying on filename or
    feature-shape fallbacks.
    """
    roots = [path.resolve() for path in resolve_dataset_dirs(dirs)]
    discovered: set[Path] = set()
    for root in roots:
        if root.is_dir():
            discovered.update(path.resolve() for path in root.rglob("*.pkl"))
        elif root.is_file() and root.suffix == ".pkl":
            discovered.add(root)
        elif not root.exists():
            raise FileNotFoundError(f"dataset path does not exist: {root}")
        else:
            raise ValueError(
                f"dataset path must be a directory or .pkl chunk file: {root}"
            )
    files = sorted(discovered)
    if not files:
        raise FileNotFoundError(f"no .pkl dataset files found under {roots}")

    manifest_cache = {}
    selected = []
    for fpath in files:
        meta_path = next(
            (
                parent / META_FILENAME
                for parent in fpath.parents
                if (parent / META_FILENAME).is_file()
            ),
            None,
        )
        if meta_path is None:
            raise ValueError(f"dataset chunk has no ancestor {META_FILENAME}: {fpath}")
        meta_path = meta_path.resolve()
        if meta_path not in manifest_cache:
            manifest_cache[meta_path] = _read_manifest(meta_path)
        manifest = manifest_cache[meta_path]
        if fpath not in manifest["chunk_counts"]:
            raise _manifest_error(meta_path, f"unregistered pickle file {fpath}")
        selected.append((fpath, manifest, manifest["chunk_counts"][fpath]))

    manifests = list({item[1]["path"]: item[1] for item in selected}.values())
    obs_radius = {m["obs_radius"] for m in manifests}
    communication_radius = {m["communication_radius"] for m in manifests}
    channels = {tuple(m["feature_channels"]) for m in manifests}
    if len(obs_radius) > 1:
        raise ValueError(f"inconsistent obs_radius across datasets: {obs_radius}")
    if len(communication_radius) > 1:
        raise ValueError(
            "inconsistent communication_radius across datasets: "
            f"{communication_radius}"
        )
    if len(channels) > 1:
        raise ValueError(f"inconsistent feature_channels across datasets: {channels}")
    merged = {
        "schema_version": DATASET_SCHEMA_VERSION,
        "obs_radius": next(iter(obs_radius)),
        "communication_radius": next(iter(communication_radius)),
        "feature_channels": list(next(iter(channels))),
        "num_configurations": sum(item[2] for item in selected),
        "num_chunks": len(selected),
    }
    selected_by_manifest = {
        manifest["path"]: {item[0] for item in selected if item[1] is manifest}
        for manifest in manifests
    }
    selected_instance_counts = Counter()
    assignments = {}
    for fpath, manifest, _ in selected:
        selected_instance_counts.update(manifest["chunk_instance_counts"][fpath])
        for key in manifest["chunk_instance_counts"][fpath]:
            assignment = manifest["split"]["assignments"][key]
            if key in assignments and assignments[key] != assignment:
                raise ValueError(
                    f"conflicting assignment for {key!r}: "
                    f"{assignments[key]!r} != {assignment!r}"
                )
            assignments[key] = assignment
    if len(manifests) == 1:
        seed = manifests[0]["split"]["seed"]
        val_fraction = manifests[0]["split"]["val_fraction"]
    else:
        seed = None
        val_fraction = None
    split = make_split_metadata(
        selected_instance_counts,
        inherited={
            "seed": seed,
            "val_fraction": val_fraction,
            "assignments": assignments,
        },
    )
    merged["num_instances"] = len(selected_instance_counts)
    merged["split"] = split
    adjusted_manifests = [m for m in manifests if "supervision" in m]
    if adjusted_manifests and len(manifests) > 1:
        if len(adjusted_manifests) != len(manifests):
            raise ValueError("cannot combine masked and unmasked datasets")
        supervisions = [m["supervision"] for m in manifests]
        if any(
            s["policy"] != "goal_stay_keep_ratio" for s in supervisions
        ):
            raise ValueError(
                "combining masked datasets requires goal_stay_keep_ratio policy"
            )
        ratios = {s["goal_stay_keep_ratio"] for s in supervisions}
        if len(ratios) != 1:
            raise ValueError(
                "masked datasets must use the same goal_stay_keep_ratio"
            )
        if any(
            selected_by_manifest[m["path"]] != set(m["chunk_counts"])
            for m in manifests
        ):
            raise ValueError(
                "combining supervision requires complete masked datasets"
            )
        counts = {
            key: sum(s[key] for s in supervisions)
            for key in (
                "num_raw_labels", "num_supervised_labels",
                "num_goal_stay_labels", "num_supervised_goal_stay_labels",
                "base_configurations",
            )
        }
        merged["supervision"] = {
            "policy": "goal_stay_keep_ratio",
            "goal_stay_keep_ratio": next(iter(ratios)),
            **counts,
            "supervised_fraction": (
                counts["num_supervised_labels"] / counts["num_raw_labels"]
            ),
            "sources": [
                {
                    "manifest_path": str(m["path"]),
                    "supervision": dict(m["supervision"]),
                }
                for m in manifests
            ],
        }
    elif adjusted_manifests:
        manifest = adjusted_manifests[0]
        if selected_by_manifest[manifest["path"]] == set(manifest["chunk_counts"]):
            merged["supervision"] = manifest["supervision"]
    return [item[0] for item in selected], merged


class StreamingChunkDataset(IterableDataset):
    """Iterable dataset that streams configurations from chunk files on disk.

    ``split`` selects the persisted parent-instance membership to yield.

    ``extra`` is an optional live list of in-RAM configurations (e.g. DAgger
    online-aggregated data) mixed into the ``train`` split, spread evenly across
    chunks each epoch, so streaming supports dataset aggregation like the RAM path.
    """

    def __init__(
        self,
        files,
        *,
        split_assignments,
        split: str = "train",
        seed: int = 0,
        extra=None,
    ) -> None:
        super().__init__()
        self.files = [str(f) for f in files]
        if split not in {"train", "val"}:
            raise ValueError("split must be 'train' or 'val'")
        if not isinstance(split_assignments, Mapping):
            raise TypeError("split_assignments must be a mapping")
        self.split_assignments = dict(split_assignments)
        self.split = split
        self.seed = seed
        self.extra = extra  # live reference; snapshotted per epoch (train only)
        # A shared scalar keeps persistent worker copies in sync with the main
        # process.  A normal Python int would leave workers permanently on the
        # first epoch they observed.
        self._epoch = torch.zeros((), dtype=torch.int64).share_memory_()

    @property
    def epoch(self) -> int:
        return int(self._epoch.item())

    def set_epoch(self, epoch: int) -> None:
        self._epoch.fill_(int(epoch))

    def _chunk_portion(self, chunk):
        """Select persisted split membership."""
        portion = []
        for item in chunk:
            parent_id = getattr(item, "parent_instance_id", None)
            if not isinstance(parent_id, str) or not parent_id:
                raise ValueError(
                    "graph parent_instance_id must be a non-empty string; "
                    "old data requires raw reconversion"
                )
            if parent_id not in self.split_assignments:
                raise ValueError(f"unknown parent_instance_id {parent_id!r}")
            if self.split_assignments[parent_id] == self.split:
                portion.append(item)
        return portion

    def __iter__(self):
        import pickle
        import random

        from torch.utils.data import get_worker_info

        # Read shared state once so an epoch cannot change halfway through a
        # worker's iterator.
        epoch = int(self._epoch.item())
        rng = random.Random(self.seed + epoch)
        files = list(self.files)
        rng.shuffle(files)
        extra = list(self.extra) if (self.extra and self.split == "train") else []
        for item in extra:
            parent_id = getattr(item, "parent_instance_id", None)
            if not isinstance(parent_id, str) or parent_id not in self.split_assignments:
                raise ValueError(
                    f"unknown training extra parent_instance_id {parent_id!r}"
                )
            if self.split_assignments[parent_id] != "train":
                raise ValueError(
                    f"training extra {parent_id!r} is not assigned to train"
                )
        rng.shuffle(extra)
        num_files = len(files)
        indexed_files = list(enumerate(files))
        worker = get_worker_info()
        if worker is not None:
            indexed_files = indexed_files[worker.id :: worker.num_workers]
        for file_index, fpath in indexed_files:
            with open(fpath, "rb") as f:
                chunk = pickle.load(f)
            portion = self._chunk_portion(chunk)
            if extra:
                # Use the pre-sharding file index so multiple workers neither
                # duplicate nor drop online DAgger samples.
                portion = portion + extra[file_index::num_files]
            rng.shuffle(portion)  # full shuffle of this chunk's portion
            yield from portion


def load_pyg_dataset(dataset_dir, n_jobs: int = 1):
    """Load and concatenate all configurations from one or more folders.

    Returns ``(dataset, meta)`` where ``dataset`` is a flat list of PyG ``Data``.
    """
    from joblib import Parallel, delayed
    from tqdm import tqdm

    files, meta = discover_dataset(dataset_dir)
    logger.info(f"found {len(files)} dataset file(s)")

    def load_file(fpath):
        with open(fpath, "rb") as f:
            return pickle.load(f)

    parts = [
        r
        for r in tqdm(
            Parallel(return_as="generator", n_jobs=n_jobs)(
                delayed(load_file)(fpath) for fpath in files
            ),
            desc="load dataset",
            total=len(files),
        )
    ]
    dataset = []
    for part in parts:
        for item in part:
            for attribute in ("instance_id", "parent_instance_id"):
                value = getattr(item, attribute, None)
                if not isinstance(value, str) or not value:
                    raise ValueError(
                        f"graph {attribute} must be a non-empty string; "
                        "old data requires raw reconversion"
                    )
            if item.parent_instance_id not in meta["split"]["assignments"]:
                raise ValueError(
                    f"unknown parent_instance_id {item.parent_instance_id!r}; "
                    "raw reconversion is required"
                )
        dataset.extend(part)

    if len(dataset) != meta["num_configurations"]:
        raise ValueError(
            "dataset configuration count does not match its manifest: "
            f"loaded {len(dataset)}, expected {meta['num_configurations']}"
        )
    logger.info(
        f"loaded {len(dataset)} configurations "
        f"(obs_radius={meta.get('obs_radius')}, channels={meta.get('feature_channels')})"
    )
    return dataset, meta
