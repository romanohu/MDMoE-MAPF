"""Validated MovingAI parsing and fixed-artifact helpers."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

import numpy as np
from pogema import GridConfig


def _positive_decimal(value: str, name: str) -> int:
    if re.fullmatch(r"[1-9][0-9]*", value) is None:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def parse_movingai_map(text: str) -> np.ndarray:
    lines = text.splitlines()
    if len(lines) < 5 or lines[0] != "type octile" or lines[3] != "map":
        raise ValueError("invalid MovingAI map header")
    if not lines[1].startswith("height ") or not lines[2].startswith("width "):
        raise ValueError("invalid MovingAI map dimensions")
    height = _positive_decimal(lines[1][7:], "height")
    width = _positive_decimal(lines[2][6:], "width")
    rows = lines[4:]
    if len(rows) != height or any(len(row) != width for row in rows):
        raise ValueError("map rows do not match dimensions")
    if any(set(row) - {".", "@", "T"} for row in rows):
        raise ValueError("invalid MovingAI map cell")
    return np.asarray([[cell != "." for cell in row] for row in rows], dtype=np.uint8)


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _content_id(value: dict) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True, allow_nan=False).encode("utf-8")
    return _sha256(encoded)


def _safe_relative_path(root: Path, value: object) -> Path:
    if not isinstance(value, str) or "\\" in value:
        raise ValueError("manifest path must be relative")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError("manifest path escapes dataset")
    result = root
    for part in path.parts:
        result /= part
        if result.is_symlink():
            raise ValueError("stored artifact paths must not contain symlinks")
    return result


def _record_file(root: Path, record: dict, expected_path: str) -> bytes:
    if record.get("path") != expected_path:
        raise ValueError("unexpected stored artifact path")
    path = _safe_relative_path(root, record["path"])
    if not path.is_file():
        raise ValueError("stored artifact is missing")
    payload = path.read_bytes()
    if _sha256(payload) != record.get("sha256"):
        raise ValueError("stored artifact SHA-256 mismatch")
    return payload


def _instance_record(map_record: dict, scenario_record: dict, count: int) -> dict:
    benchmark_id = _content_id({
        "map_path": map_record["path"], "map_sha256": map_record["sha256"],
        "scenario_path": scenario_record["path"],
        "scenario_sha256": scenario_record["sha256"], "num_agents": count,
    })
    return {
        "map_name": map_record["name"], "scenario_name": scenario_record["name"],
        "scenario_index": scenario_record["scenario_index"], "num_agents": count,
        "benchmark_instance_id": benchmark_id,
    }


@dataclass(frozen=True)
class MovingAIInstance:
    index: int
    map_name: str
    scenario_name: str
    scenario_index: int
    num_agents: int
    benchmark_instance_id: str
    grid_config: GridConfig
