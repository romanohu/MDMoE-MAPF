"""Deterministic explicit-count sampling across flat raw-trajectory sources."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import pickle
from pathlib import Path
import random
from collections.abc import Mapping, Sequence
from typing import Any, Iterator

import yaml


SELECTION_SCHEMA_VERSION = 2
SELECTION_ALGORITHM = "per-source-count-v1"
RAW_MANIFEST_FILENAME = "raw_manifest.yaml"
RAW_MANIFEST_SCHEMA_VERSION = 1
RAW_DATASET_FORMAT = "lagat-raw-trajectories-v1"


def ensure_fresh_conversion_output(
    out_dir: str | Path,
    *,
    selection_manifest: str = "selection_manifest.json",
    chunk_prefix: str = "chunk",
) -> None:
    """Refuse to replace provenance or partial/complete converted data."""

    out_dir = Path(out_dir)
    conflicts = [
        path
        for path in (
            out_dir / selection_manifest,
            out_dir / "meta.yaml",
        )
        if path.exists()
    ]
    conflicts.extend(out_dir.glob(f"{chunk_prefix}_*"))
    conflicts.extend(out_dir.rglob("*.pkl"))
    if conflicts:
        raise FileExistsError(
            f"refusing to overwrite existing conversion output at {out_dir}: "
            f"{conflicts[0]}"
        )


@dataclass(frozen=True)
class RawFileInventory:
    """One raw pickle and the metadata needed to sample it."""

    path: Path
    relative_path: Path
    metadata_path: Path
    num_instances: int
    num_configurations: int
    byte_size: int
    sha256: str


@dataclass(frozen=True)
class RawFileSelection:
    """Selected local indices for one raw pickle.

    ``selected_indices=None`` means every instance in the file is selected.
    """

    inventory: RawFileInventory
    selected_indices: tuple[int, ...] | None

    @property
    def num_selected(self) -> int:
        if self.selected_indices is None:
            return self.inventory.num_instances
        return len(self.selected_indices)


@dataclass(frozen=True)
class RawSourceSelection:
    path: Path
    requested_num_instances: int | None
    num_available: int
    num_selected: int
    files: tuple[RawFileSelection, ...]


@dataclass(frozen=True)
class RawSelectionPlan:
    """Complete, reproducible selection plan for one conversion run."""

    seed: int
    available_num_instances: int
    selected_num_instances: int
    obs_radius: int
    sources: tuple[RawSourceSelection, ...]


def _validate_nonnegative_int(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _validate_positive_int(value: Any, name: str) -> int:
    value = _validate_nonnegative_int(value, name)
    if value == 0:
        raise ValueError(f"{name} must be positive")
    return value


class _HashingReader:
    """Hash every byte consumed from one sequential binary stream."""

    def __init__(self, stream) -> None:
        self.stream = stream
        self.hasher = hashlib.sha256()

    def read(self, size: int = -1) -> bytes:
        data = self.stream.read(size)
        self.hasher.update(data)
        return data

    def readline(self, size: int = -1) -> bytes:
        data = self.stream.readline(size)
        self.hasher.update(data)
        return data

    def readinto(self, buffer) -> int:
        count = self.stream.readinto(buffer)
        if count:
            self.hasher.update(memoryview(buffer)[:count])
        return count

    def drain(self) -> None:
        while self.read(1024 * 1024):
            pass

    def hexdigest(self) -> str:
        return self.hasher.hexdigest()


def _load_raw_pickle(inventory: RawFileInventory) -> list:
    """Load and authenticate one pickle through a single sequential open."""

    path = inventory.path
    try:
        with path.open("rb") as stream:
            reader = _HashingReader(stream)
            raw = pickle.load(reader)
            # A pickle stops at its STOP opcode; hash any trailing bytes too.
            reader.drain()
            digest = reader.hexdigest()
    except Exception as exc:
        if isinstance(exc, ValueError) and str(exc).startswith("raw pickle"):
            raise
        raise ValueError(f"failed to load raw trajectory pickle {path}: {exc}") from exc

    if digest != inventory.sha256:
        raise ValueError(f"raw pickle SHA-256 mismatch: {path}")
    if not isinstance(raw, list):
        raise ValueError(
            f"raw trajectory pickle {path} must contain a list, "
            f"got {type(raw).__name__}"
        )
    if len(raw) != inventory.num_instances:
        raise ValueError(
            f"raw pickle {path} contains {len(raw)} instances; "
            f"manifest declares {inventory.num_instances}"
        )
    return raw


def _discover_raw_manifests(root: Path) -> dict[Path, Path]:
    manifests_by_run_root = {}
    seen_paths = set()
    candidates = sorted(
        (
            candidate
            for candidate in root.rglob(RAW_MANIFEST_FILENAME)
            if candidate.parent.name == ".hydra"
        ),
        key=lambda candidate: candidate.relative_to(root).as_posix(),
    )
    for candidate in candidates:
        if candidate.is_symlink():
            raise ValueError(f"raw manifest must not be a symlink: {candidate}")
        try:
            manifest_path = candidate.resolve(strict=True)
            manifest_path.relative_to(root)
        except (OSError, ValueError) as exc:
            raise ValueError(
                f"raw manifest resolves outside source folder: {candidate}"
            ) from exc
        if not manifest_path.is_file():
            raise ValueError(f"raw manifest is not a regular file: {candidate}")
        if manifest_path in seen_paths:
            raise ValueError(
                f"raw manifest is included more than once: {manifest_path}"
            )
        seen_paths.add(manifest_path)
        run_root = manifest_path.parent.parent
        if run_root in manifests_by_run_root:
            raise ValueError(f"multiple raw manifests own run folder {run_root}")
        manifests_by_run_root[run_root] = manifest_path
    return manifests_by_run_root


def _load_raw_manifest(manifest_path: Path) -> Mapping[str, Any]:
    try:
        with manifest_path.open() as stream:
            manifest = yaml.safe_load(stream)
    except Exception as exc:
        raise ValueError(f"cannot read raw manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, Mapping):
        raise ValueError(f"raw manifest {manifest_path} must contain a mapping")
    return manifest


def _parse_raw_manifest(
    manifest_path: Path,
) -> tuple[int, dict[Path, dict[str, int | str]]]:
    """Validate one sealed run manifest and return its file inventory."""

    manifest = _load_raw_manifest(manifest_path)
    expected_keys = {
        "schema_version",
        "format",
        "sealed",
        "target_reached",
        "requested_num_instances",
        "persisted_num_instances",
        "persisted_num_configurations",
        "obs_radius",
        "files",
    }
    if set(manifest) != expected_keys:
        raise ValueError(
            f"raw manifest {manifest_path} must contain exactly {sorted(expected_keys)}"
        )
    schema_version = manifest["schema_version"]
    if (
        not isinstance(schema_version, int)
        or isinstance(schema_version, bool)
        or schema_version != RAW_MANIFEST_SCHEMA_VERSION
    ):
        raise ValueError(
            f"unsupported raw manifest schema_version in {manifest_path}: "
            f"{schema_version}"
        )
    if manifest["format"] != RAW_DATASET_FORMAT:
        raise ValueError(
            f"unsupported raw dataset format in {manifest_path}: {manifest['format']}"
        )
    if manifest["sealed"] is not True:
        raise ValueError(f"raw manifest is not sealed: {manifest_path}")
    if not isinstance(manifest["target_reached"], bool):
        raise ValueError(f"target_reached in {manifest_path} must be a boolean")

    requested = _validate_nonnegative_int(
        manifest["requested_num_instances"],
        f"requested_num_instances in {manifest_path}",
    )
    persisted = _validate_nonnegative_int(
        manifest["persisted_num_instances"],
        f"persisted_num_instances in {manifest_path}",
    )
    persisted_configurations = _validate_nonnegative_int(
        manifest["persisted_num_configurations"],
        f"persisted_num_configurations in {manifest_path}",
    )
    if persisted > requested:
        raise ValueError(
            f"persisted_num_instances exceeds requested_num_instances in "
            f"{manifest_path}"
        )
    if manifest["target_reached"] != (persisted == requested):
        raise ValueError(
            f"target_reached disagrees with persisted/requested counts in "
            f"{manifest_path}"
        )
    obs_radius = _validate_positive_int(
        manifest["obs_radius"], f"obs_radius in {manifest_path}"
    )

    file_entries = manifest["files"]
    if not isinstance(file_entries, Sequence) or isinstance(file_entries, (str, bytes)):
        raise ValueError(f"files in {manifest_path} must be a list")

    run_root = manifest_path.parent.parent.resolve()
    parsed: dict[Path, dict[str, int | str]] = {}
    instance_total = 0
    configuration_total = 0
    entry_keys = {
        "path",
        "num_instances",
        "num_configurations",
        "byte_size",
        "sha256",
    }
    for index, entry in enumerate(file_entries):
        context = f"files[{index}] in {manifest_path}"
        if not isinstance(entry, Mapping) or set(entry) != entry_keys:
            raise ValueError(f"{context} must contain exactly {sorted(entry_keys)}")
        relative_text = entry["path"]
        if not isinstance(relative_text, str) or not relative_text:
            raise ValueError(f"path in {context} must be a non-empty string")
        relative_path = Path(relative_text)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"path in {context} must stay inside the raw run folder")
        resolved = (run_root / relative_path).resolve()
        try:
            resolved.relative_to(run_root)
        except ValueError as exc:
            raise ValueError(
                f"path in {context} resolves outside the raw run folder"
            ) from exc
        if resolved in parsed:
            raise ValueError(
                f"duplicate raw file path in {manifest_path}: {relative_text}"
            )
        if not resolved.is_file():
            raise ValueError(
                f"raw file declared by {manifest_path} does not exist: {resolved}"
            )

        num_instances = _validate_positive_int(
            entry["num_instances"], f"num_instances in {context}"
        )
        num_configurations = _validate_nonnegative_int(
            entry["num_configurations"], f"num_configurations in {context}"
        )
        byte_size = _validate_positive_int(
            entry["byte_size"], f"byte_size in {context}"
        )
        sha256 = entry["sha256"]
        if (
            not isinstance(sha256, str)
            or len(sha256) != 64
            or any(character not in "0123456789abcdef" for character in sha256)
        ):
            raise ValueError(f"sha256 in {context} must be 64 lowercase hex digits")
        stat = resolved.stat()
        if stat.st_size != byte_size:
            raise ValueError(
                f"raw file size does not match {manifest_path}: {resolved}"
            )
        parsed[resolved] = {
            "num_instances": num_instances,
            "num_configurations": num_configurations,
            "byte_size": byte_size,
            "sha256": sha256,
        }
        instance_total += num_instances
        configuration_total += num_configurations

    if instance_total != persisted:
        raise ValueError(
            f"per-file instance counts do not sum to persisted_num_instances in "
            f"{manifest_path}"
        )
    if configuration_total != persisted_configurations:
        raise ValueError(
            f"per-file configuration counts do not sum to "
            f"persisted_num_configurations in {manifest_path}"
        )
    return obs_radius, parsed


def inventory_raw_folder(path: str | Path) -> tuple[list[RawFileInventory], int]:
    """Discover and count every raw pickle below a source folder.

    Each raw run must have a sealed ``.hydra/raw_manifest.yaml``.  Planning
    reads each manifest once and never deserialises a trajectory pickle.
    """

    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"raw dataset folder does not exist: {root}")
    manifests_by_run_root = _discover_raw_manifests(root)
    radii = set()
    entries_by_path = {}
    for manifest_path in manifests_by_run_root.values():
        radius, entries = _parse_raw_manifest(manifest_path)
        if entries:
            radii.add(radius)
        for raw_path, entry in entries.items():
            if raw_path in entries_by_path:
                raise ValueError(
                    f"raw pickle is declared by multiple manifests: {raw_path}"
                )
            entries_by_path[raw_path] = (manifest_path, entry)

    if not entries_by_path:
        raise FileNotFoundError(f"no raw trajectory .pkl files found under {root}")

    inventory = []
    for raw_path in sorted(
        entries_by_path, key=lambda path: path.relative_to(root).as_posix()
    ):
        manifest_path, entry = entries_by_path[raw_path]
        inventory.append(
            RawFileInventory(
                path=raw_path,
                relative_path=raw_path.relative_to(root),
                metadata_path=manifest_path,
                num_instances=entry["num_instances"],
                num_configurations=entry["num_configurations"],
                byte_size=entry["byte_size"],
                sha256=entry["sha256"],
            )
        )
    if len(radii) != 1:
        raise ValueError(
            f"inconsistent obs_radius values under raw dataset folder {root}: "
            f"{sorted(radii)}"
        )
    if sum(raw_file.num_instances for raw_file in inventory) == 0:
        raise ValueError(f"no raw trajectory instances found under {root}")
    return inventory, next(iter(radii))


def sample_instance_indices(
    file_sizes: Sequence[int], quota: int, seed: int
) -> list[tuple[int, ...] | None]:
    """Uniformly sample a flat instance population and map it back to files."""

    sizes = [
        _validate_nonnegative_int(size, f"file_sizes[{index}]")
        for index, size in enumerate(file_sizes)
    ]
    quota = _validate_nonnegative_int(quota, "quota")
    seed = _validate_nonnegative_int(seed, "seed")
    capacity = sum(sizes)
    if quota > capacity:
        raise ValueError(
            f"requested {quota} instances, but only {capacity} are available"
        )
    if quota == capacity:
        return [None for _ in sizes]

    selected_global = sorted(random.Random(seed).sample(range(capacity), quota))
    selected_by_file: list[list[int]] = [[] for _ in sizes]
    file_index = 0
    offset = 0
    for global_index in selected_global:
        while file_index < len(sizes) and global_index >= offset + sizes[file_index]:
            offset += sizes[file_index]
            file_index += 1
        selected_by_file[file_index].append(global_index - offset)
    return [tuple(indices) for indices in selected_by_file]


def _validate_sources(sources: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(sources, Sequence) or isinstance(sources, (str, bytes)):
        raise ValueError("sources must be a list")
    if not sources:
        raise ValueError("sources must not be empty")
    parsed = []
    for index, source in enumerate(sources):
        if not isinstance(source, Mapping) or set(source) != {"path", "num_instances"}:
            raise ValueError(
                f"sources[{index}] must contain exactly path and num_instances"
            )
        path = source["path"]
        if not isinstance(path, (str, Path)):
            raise ValueError(f"sources[{index}].path must be a folder path")
        quota = source["num_instances"]
        if quota is not None:
            quota = _validate_positive_int(quota, f"sources[{index}].num_instances")
        parsed.append(
            {"path": Path(path).expanduser().resolve(), "num_instances": quota}
        )
    return parsed


def build_raw_selection_plan(*, sources, seed: int = 0) -> RawSelectionPlan:
    """Inventory flat raw sources and sample each explicit quota independently."""
    seed = _validate_nonnegative_int(seed, "seed")
    parsed = _validate_sources(sources)
    paths = [source["path"] for source in parsed]
    for index, path in enumerate(paths):
        for other in paths[index + 1 :]:
            if path == other or path in other.parents or other in path.parents:
                raise ValueError(
                    f"source folders must not duplicate or overlap: {path} and {other}"
                )

    planned = []
    seen_files = set()
    radii = set()
    for source_index, source in enumerate(parsed):
        inventory, radius = inventory_raw_folder(source["path"])
        radii.add(radius)
        for raw_file in inventory:
            if raw_file.path in seen_files:
                raise ValueError(
                    f"raw pickle is included by multiple sources: {raw_file.path}"
                )
            seen_files.add(raw_file.path)
        available = sum(raw_file.num_instances for raw_file in inventory)
        quota = (
            available if source["num_instances"] is None else source["num_instances"]
        )
        if quota > available:
            raise ValueError(
                f"source {source['path']} requested {quota} instances, but only "
                f"{available} are available"
            )
        indices = sample_instance_indices(
            [raw_file.num_instances for raw_file in inventory],
            quota,
            seed + source_index,
        )
        planned.append(
            RawSourceSelection(
                path=source["path"],
                requested_num_instances=source["num_instances"],
                num_available=available,
                num_selected=quota,
                files=tuple(
                    RawFileSelection(raw_file, selected)
                    for raw_file, selected in zip(inventory, indices)
                ),
            )
        )
    if len(radii) != 1:
        raise ValueError(
            f"inconsistent obs_radius values across raw sources: {sorted(radii)}"
        )
    return RawSelectionPlan(
        seed=seed,
        available_num_instances=sum(source.num_available for source in planned),
        selected_num_instances=sum(source.num_selected for source in planned),
        obs_radius=next(iter(radii)),
        sources=tuple(planned),
    )


def iter_selected_raw_batches(
    plan: RawSelectionPlan,
) -> Iterator[tuple[RawFileSelection, list]]:
    """Load one selected raw file at a time, exactly once."""
    for source in plan.sources:
        for selected_file in source.files:
            if selected_file.num_selected == 0:
                continue
            raw = _load_raw_pickle(selected_file.inventory)
            batch = (
                raw
                if selected_file.selected_indices is None
                else [raw[index] for index in selected_file.selected_indices]
            )
            yield selected_file, batch
            del batch, raw


def selection_manifest(plan: RawSelectionPlan) -> dict[str, Any]:
    sources = []
    for source in plan.sources:
        files = []
        for selected_file in source.files:
            inventory = selected_file.inventory
            files.append(
                {
                    "path": inventory.relative_path.as_posix(),
                    "sha256": inventory.sha256,
                    "available_instances": inventory.num_instances,
                    "selected_indices": "all"
                    if selected_file.selected_indices is None
                    else list(selected_file.selected_indices),
                }
            )
        sources.append(
            {
                "path": str(source.path),
                "requested_num_instances": source.requested_num_instances,
                "files": files,
            }
        )
    return {
        "schema_version": SELECTION_SCHEMA_VERSION,
        "algorithm": SELECTION_ALGORITHM,
        "seed": plan.seed,
        "obs_radius": plan.obs_radius,
        "selected_num_instances": plan.selected_num_instances,
        "sources": sources,
    }


def write_selection_manifest(
    plan: RawSelectionPlan, path: str | Path
) -> dict[str, Any]:
    manifest = selection_manifest(plan)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    return manifest
