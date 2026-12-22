"""Pinned preparation and validation of the derived random512 population."""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from typing import Iterator

import numpy as np
from numba import njit
from pogema import GridConfig

from .movingai_io import (
    MovingAIInstance,
    _content_id,
    _instance_record,
    _record_file,
    _sha256,
    parse_movingai_map,
)


MAP_NAME = "random512-20-0.map"
MAP_SHA256 = "be06c419982ad8e722668dd60da8e3353f958be89056f3bb2f67b441e4b9c6ed"
MAP_SHAPE = (512, 512)
FREE_CELL_COUNT = 209281
AGENT_COUNTS = (1000, 10000, 100000)
PREPARATION_SEED = 123
ARCHIVE = {
    "url": "https://movingai.com/benchmarks/random/random-map.zip",
    "bytes": 2806388,
    "sha256": "0b4a655e7b112c6b38d07495834fc3890100367f2f7a75493a16cdb2d730a663",
}

_TOP_LEVEL_KEYS = {
    "kind", "schema_version", "mode", "protocol", "sources", "attribution",
    "maps", "scenarios", "instances", "set_id",
}
_MAP_KEYS = {"name", "path", "source_member", "sha256", "height", "width"}
_PLACEMENT_KEYS = {
    "name", "path", "sha256", "map_name", "scenario_index", "num_rows",
}
_INSTANCE_KEYS = {
    "map_name", "scenario_name", "scenario_index", "num_agents",
    "benchmark_instance_id",
}


def _canonical_json(value: object) -> bytes:
    return (json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ) + "\n").encode("utf-8")


def _validate_start_goal_bound(value: int | None) -> None:
    if value is not None and (type(value) is not int or value <= 0):
        raise ValueError("max_start_goal_distance must be a positive integer")


@njit(cache=True)
def _bounded_goal_candidates(
    obstacles, start_cell, bound, stamp, visited, queue, queue_distance,
    candidates, goal_used,
):
    height, width = obstacles.shape
    head, tail, count = 0, 1, 0
    queue[0], queue_distance[0] = start_cell, 0
    visited[start_cell] = stamp
    while head < tail:
        cell, distance = queue[head], queue_distance[head]
        head += 1
        if distance > 0 and not goal_used[cell]:
            candidates[count] = cell
            count += 1
        if distance == bound:
            continue
        row, col = cell // width, cell % width
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = row + dr, col + dc
            if 0 <= nr < height and 0 <= nc < width and not obstacles[nr, nc]:
                neighbor = nr * width + nc
                if visited[neighbor] != stamp:
                    visited[neighbor] = stamp
                    queue[tail], queue_distance[tail] = neighbor, distance + 1
                    tail += 1
    return count


def _generate_placements(
    obstacles: np.ndarray, *, max_start_goal_distance: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    from scipy.ndimage import label

    _validate_start_goal_bound(max_start_goal_distance)
    if obstacles.shape != MAP_SHAPE:
        raise ValueError("random512 map dimensions do not match protocol")
    free = np.argwhere(obstacles == 0)
    if len(free) != FREE_CELL_COUNT or len(free) < AGENT_COUNTS[-1]:
        raise ValueError("random512 free-cell capacity does not match protocol")
    _, components = label(obstacles == 0, structure=np.array([
        [0, 1, 0], [1, 1, 1], [0, 1, 0],
    ]))
    if components != 1:
        raise ValueError("random512 free cells must be four-neighbor connected")
    rng = np.random.Generator(np.random.PCG64(PREPARATION_SEED))
    starts = free[rng.permutation(len(free))[:AGENT_COUNTS[-1]]]
    if max_start_goal_distance is None:
        goals = free[rng.permutation(len(free))[:AGENT_COUNTS[-1]]]
        return starts, goals

    blocked = np.asarray(obstacles != 0, dtype=np.bool_)
    cell_count = blocked.size
    visited = np.zeros(cell_count, dtype=np.int64)
    queue = np.empty(cell_count, dtype=np.int64)
    queue_distance = np.empty(cell_count, dtype=np.int64)
    candidates = np.empty(cell_count, dtype=np.int64)
    used = np.zeros(cell_count, dtype=np.bool_)
    goals = np.empty_like(starts)
    width = blocked.shape[1]
    search_bound = min(max_start_goal_distance, cell_count - 1)
    for index, (row, col) in enumerate(starts):
        count = _bounded_goal_candidates(
            blocked, int(row * width + col), search_bound, index + 1,
            visited, queue, queue_distance, candidates, used,
        )
        if count == 0:
            raise ValueError(
                f"agent {index} has no unassigned goal within "
                f"{max_start_goal_distance} steps"
            )
        chosen = candidates[int(rng.integers(count))]
        used[chosen] = True
        goals[index] = (chosen // width, chosen % width)
    return starts, goals


def _generation_protocol(max_start_goal_distance: int | None) -> dict:
    _validate_start_goal_bound(max_start_goal_distance)
    protocol = {
        "generation": "pcg64_free_cell_permutations",
        "seed": PREPARATION_SEED,
        "coordinates": "row_column",
        "agent_counts": list(AGENT_COUNTS),
    }
    if max_start_goal_distance is not None:
        protocol["generation"] = "pcg64_bounded_bfs"
        protocol["max_start_goal_distance"] = max_start_goal_distance
    return protocol


def _build_manifest(
    map_record: dict, placement_record: dict, *,
    max_start_goal_distance: int | None = None,
) -> dict:
    body = {
        "kind": "movingai_random512",
        "schema_version": 1 if max_start_goal_distance is None else 2,
        "mode": "derived",
        "protocol": _generation_protocol(max_start_goal_distance),
        "sources": {"random-map.zip": ARCHIVE},
        "attribution": "https://movingai.com/benchmarks/grids.html",
        "maps": [map_record],
        "scenarios": [placement_record],
        "instances": [
            _instance_record(map_record, placement_record, count)
            for count in AGENT_COUNTS
        ],
    }
    return {**body, "set_id": _content_id(body)}


def prepare_random512_eval(
    output_dir: Path, *, max_start_goal_distance: int | None = None,
) -> dict:
    _validate_start_goal_bound(max_start_goal_distance)
    root = Path(output_dir).resolve()
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        manifest = load_random512_manifest(root)
        if (manifest["protocol"].get("max_start_goal_distance")
                != max_start_goal_distance):
            raise ValueError(
                "existing population distance bound does not match request"
            )
        return manifest
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError("output directory is nonempty but incomplete")

    map_path = Path(__file__).resolve().parents[2] / "maps" / MAP_NAME
    map_payload = map_path.read_bytes()
    if _sha256(map_payload) != MAP_SHA256:
        raise ValueError("bundled random512 map SHA-256 mismatch")
    obstacles = parse_movingai_map(map_payload.decode("utf-8"))
    starts, goals = _generate_placements(
        obstacles, max_start_goal_distance=max_start_goal_distance,
    )
    placement_payload = _canonical_json({
        "starts": starts.tolist(), "goals": goals.tolist(),
    })
    map_record = {
        "name": MAP_NAME,
        "path": f"maps/{MAP_NAME}",
        "source_member": MAP_NAME,
        "sha256": _sha256(map_payload),
        "height": int(obstacles.shape[0]),
        "width": int(obstacles.shape[1]),
    }
    placement_record = {
        "name": "placements.json",
        "path": "placements.json",
        "sha256": _sha256(placement_payload),
        "map_name": MAP_NAME,
        "scenario_index": 0,
        "num_rows": AGENT_COUNTS[-1],
    }
    manifest = _build_manifest(
        map_record, placement_record,
        max_start_goal_distance=max_start_goal_distance,
    )

    root.mkdir(parents=True, exist_ok=True)
    (root / "maps").mkdir()
    (root / "maps" / MAP_NAME).write_bytes(map_payload)
    (root / "placements.json").write_bytes(placement_payload)
    manifest_path.write_bytes(_canonical_json(manifest))
    return load_random512_manifest(root)


def _placement_array(rows: object) -> np.ndarray:
    if not isinstance(rows, list) or len(rows) != AGENT_COUNTS[-1]:
        raise ValueError("invalid placement row count")
    if any(not isinstance(row, list) or len(row) != 2
           or any(type(value) is not int for value in row) for row in rows):
        raise ValueError("placement coordinates must be integer pairs")
    try:
        return np.asarray(rows, dtype=np.int64)
    except OverflowError as error:
        raise ValueError("placement coordinates are out of range") from error


def load_random512_manifest(root: Path) -> dict:
    root = Path(root).resolve()
    manifest_path = root / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("random512 manifest is missing")
    if ({path.name for path in root.iterdir()}
            != {"manifest.json", "placements.json", "maps"}):
        raise ValueError("stored artifact inventory does not match pinned protocol")
    maps_dir = root / "maps"
    if (maps_dir.is_symlink() or not maps_dir.is_dir()
            or {path.name for path in maps_dir.iterdir()} != {MAP_NAME}):
        raise ValueError("stored map inventory does not match pinned protocol")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError("invalid random512 manifest") from error
    if not isinstance(manifest, dict) or set(manifest) != _TOP_LEVEL_KEYS:
        raise ValueError("unexpected random512 manifest schema")
    if (manifest["kind"] != "movingai_random512"
            or type(manifest["schema_version"]) is not int
            or manifest["schema_version"] not in (1, 2)
            or manifest["mode"] != "derived"
            or manifest["attribution"] != "https://movingai.com/benchmarks/grids.html"):
        raise ValueError("manifest does not match pinned protocol")
    protocol = manifest["protocol"]
    if not isinstance(protocol, dict):
        raise ValueError("manifest protocol does not match pinned protocol")
    bound = None
    if manifest["schema_version"] == 2:
        bound = protocol.get("max_start_goal_distance")
        if bound is None:
            raise ValueError("bounded protocol requires max_start_goal_distance")
        _validate_start_goal_bound(bound)
    expected_protocol = _generation_protocol(bound)
    if (set(protocol) != set(expected_protocol)
            or _content_id(protocol) != _content_id(expected_protocol)):
        raise ValueError("manifest protocol does not match pinned protocol")
    expected_sources = {"random-map.zip": ARCHIVE}
    if (not isinstance(manifest["sources"], dict)
            or _content_id(manifest["sources"]) != _content_id(expected_sources)):
        raise ValueError("manifest sources do not match pinned protocol")
    if (not isinstance(manifest["maps"], list) or len(manifest["maps"]) != 1
            or not isinstance(manifest["scenarios"], list)
            or len(manifest["scenarios"]) != 1
            or not isinstance(manifest["instances"], list)):
        raise ValueError("manifest inventories do not match pinned protocol")

    map_record = manifest["maps"][0]
    if (not isinstance(map_record, dict) or set(map_record) != _MAP_KEYS
            or map_record.get("name") != MAP_NAME
            or map_record.get("path") != f"maps/{MAP_NAME}"
            or not isinstance(map_record.get("source_member"), str)
            or PurePosixPath(map_record["source_member"]).name != MAP_NAME
            or type(map_record.get("height")) is not int
            or type(map_record.get("width")) is not int
            or (map_record["height"], map_record["width"]) != MAP_SHAPE):
        raise ValueError("invalid random512 map record")
    map_payload = _record_file(root, map_record, f"maps/{MAP_NAME}")
    try:
        obstacles = parse_movingai_map(map_payload.decode("utf-8"))
    except UnicodeDecodeError as error:
        raise ValueError("invalid random512 map") from error
    if obstacles.shape != MAP_SHAPE:
        raise ValueError("random512 map dimensions do not match protocol")

    placement_record = manifest["scenarios"][0]
    if (not isinstance(placement_record, dict)
            or set(placement_record) != _PLACEMENT_KEYS
            or placement_record.get("name") != "placements.json"
            or placement_record.get("path") != "placements.json"
            or placement_record.get("map_name") != MAP_NAME
            or type(placement_record.get("scenario_index")) is not int
            or placement_record["scenario_index"] != 0
            or type(placement_record.get("num_rows")) is not int
            or placement_record["num_rows"] != AGENT_COUNTS[-1]):
        raise ValueError("invalid random512 placement record")
    placement_payload = _record_file(root, placement_record, "placements.json")
    try:
        placements = json.loads(placement_payload.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError("invalid random512 placements") from error
    if not isinstance(placements, dict) or set(placements) != {"starts", "goals"}:
        raise ValueError("unexpected random512 placement schema")
    starts = _placement_array(placements["starts"])
    goals = _placement_array(placements["goals"])
    height, width = obstacles.shape
    for name, points in (("starts", starts), ("goals", goals)):
        if (np.any(points < 0) or np.any(points[:, 0] >= height)
                or np.any(points[:, 1] >= width)):
            raise ValueError(f"{name} are out of bounds")
        if np.any(obstacles[points[:, 0], points[:, 1]]):
            raise ValueError(f"{name} must be traversable")
        if len(np.unique(points, axis=0)) != len(points):
            raise ValueError(f"{name} must be unique")
    expected_starts, expected_goals = _generate_placements(
        obstacles, max_start_goal_distance=bound,
    )
    if (not np.array_equal(starts, expected_starts)
            or not np.array_equal(goals, expected_goals)):
        raise ValueError("placements do not match deterministic protocol")

    if (any(not isinstance(record, dict) or set(record) != _INSTANCE_KEYS
            for record in manifest["instances"])):
        raise ValueError("invalid random512 instance records")
    expected_manifest = _build_manifest(
        map_record, placement_record, max_start_goal_distance=bound,
    )
    if _content_id(manifest) != _content_id(expected_manifest):
        raise ValueError("random512 manifest identity mismatch")
    return manifest


class MovingAIRandom512EvaluationSuite:
    def __init__(
        self, dataset_dir: str | Path, *, max_episodes: int,
        obs_radius: int = 5, start: int | None = None,
        stop: int | None = None, mode: str = "derived",
    ):
        self.root = Path(dataset_dir).resolve()
        manifest = load_random512_manifest(self.root)
        if type(max_episodes) is not int or max_episodes <= 0:
            raise ValueError("max_episodes must be a positive integer")
        if type(obs_radius) is not int or obs_radius <= 0:
            raise ValueError("obs_radius must be a positive integer")
        if mode != "derived":
            raise ValueError("only derived mode is supported")
        total = len(manifest["instances"])
        if (start is None) != (stop is None):
            raise ValueError("start and stop must be specified together")
        if start is None:
            start, stop = 0, total
        if (type(start) is not int or type(stop) is not int or start < 0
                or stop <= start or stop > total):
            raise ValueError("invalid instance range")
        self.set_id = manifest["set_id"]
        self.start = start
        self.stop = stop
        self.max_episodes = max_episodes
        self.obs_radius = obs_radius
        self._manifest = manifest

    def __len__(self) -> int:
        return self.stop - self.start

    def generate(self) -> Iterator[MovingAIInstance]:
        obstacles = parse_movingai_map(
            (self.root / "maps" / MAP_NAME).read_text(encoding="utf-8")
        )
        placements = json.loads(
            (self.root / "placements.json").read_text(encoding="utf-8")
        )
        starts = _placement_array(placements["starts"])
        goals = _placement_array(placements["goals"])
        for index in range(self.start, self.stop):
            record = self._manifest["instances"][index]
            count = record["num_agents"]
            config = GridConfig(
                map=obstacles.tolist(), width=int(obstacles.shape[1]),
                height=int(obstacles.shape[0]), size=int(max(obstacles.shape)),
                num_agents=count, agents_xy=starts[:count].tolist(),
                targets_xy=goals[:count].tolist(), obs_radius=self.obs_radius,
                max_episode_steps=self.max_episodes, on_target="nothing",
                observation_type="MAPF", collision_system="soft", seed=0,
            )
            yield MovingAIInstance(
                index=index, map_name=MAP_NAME,
                scenario_name="placements.json", scenario_index=0,
                num_agents=count,
                benchmark_instance_id=record["benchmark_instance_id"],
                grid_config=config,
            )
