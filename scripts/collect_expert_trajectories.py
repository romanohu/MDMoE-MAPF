"""Collect balanced, quality-filtered expert trajectories in raw chunks."""

import csv
import hashlib
import os
import pickle
from collections import defaultdict
from pathlib import Path

import hydra
import numpy as np
from hydra.utils import instantiate
from loguru import logger
from omegaconf import OmegaConf
from tqdm import tqdm
import yaml

from moe_mapf.hydra_run import register_hydra_run_id_resolver
from moe_mapf.raw_sampling import (
    RAW_DATASET_FORMAT,
    RAW_MANIFEST_FILENAME,
    RAW_MANIFEST_SCHEMA_VERSION,
)
from moe_mapf.run_planners import (
    get_solution_quality,
    run_full_horizon_planner as run_expert,
)


register_hydra_run_id_resolver()


def build_num_agents_targets(
    num_samples: int, cands_num_agents: list[int]
) -> dict[int, int]:
    candidates = [int(value) for value in cands_num_agents]
    if not candidates:
        raise ValueError("cands_num_agents must not be empty")
    if len(set(candidates)) != len(candidates):
        raise ValueError("cands_num_agents must not contain duplicates")
    if num_samples < 0:
        raise ValueError("num_samples must be non-negative")
    base, remainder = divmod(int(num_samples), len(candidates))
    return {
        num_agents: base + (1 if index < remainder else 0)
        for index, num_agents in enumerate(candidates)
    }


def select_num_agents_for_next_sample(
    *,
    cands_num_agents: list[int],
    target_counts: dict[int, int],
    accepted_counts: dict[int, int],
) -> int | None:
    pending = [
        (index, int(num_agents))
        for index, num_agents in enumerate(cands_num_agents)
        if accepted_counts.get(int(num_agents), 0) < target_counts[int(num_agents)]
    ]
    if not pending:
        return None

    def priority(item):
        index, num_agents = item
        target = target_counts[num_agents]
        accepted = accepted_counts.get(num_agents, 0)
        completion = accepted / target if target else float("inf")
        return completion, accepted, index

    return min(pending, key=priority)[1]


def _new_agent_stats():
    return {
        "attempts": 0,
        "successes": 0,
        "accepted": 0,
        "rejected_by_subopt": 0,
        "num_data": 0,
        "sum_of_costs_subopt_total": 0.0,
        "makespan_subopt_total": 0.0,
    }


def write_solution_quality_csv(path: Path, stats, candidates: list[int]) -> None:
    total_attempts = sum(stats[n]["attempts"] for n in candidates)
    fields = [
        "num_agents",
        "attempts",
        "ratio",
        "successes",
        "success_rate",
        "accepted",
        "accept_rate",
        "rejected_by_subopt",
        "num_data",
        "mean_sum_of_costs_subopt",
        "mean_makespan_subopt",
    ]
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for num_agents in candidates:
            row = stats[num_agents]
            attempts = row["attempts"]
            accepted = row["accepted"]
            writer.writerow(
                {
                    "num_agents": num_agents,
                    "attempts": attempts,
                    "ratio": attempts / total_attempts if total_attempts else 0.0,
                    "successes": row["successes"],
                    "success_rate": (row["successes"] / attempts if attempts else 0.0),
                    "accepted": accepted,
                    "accept_rate": accepted / attempts if attempts else 0.0,
                    "rejected_by_subopt": row["rejected_by_subopt"],
                    "num_data": row["num_data"],
                    "mean_sum_of_costs_subopt": (
                        row["sum_of_costs_subopt_total"] / accepted
                        if accepted
                        else float("nan")
                    ),
                    "mean_makespan_subopt": (
                        row["makespan_subopt_total"] / accepted
                        if accepted
                        else float("nan")
                    ),
                }
            )


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_write_yaml(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w") as stream:
        yaml.safe_dump(payload, stream, sort_keys=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    _fsync_directory(path.parent)


class _HashingWriter:
    def __init__(self, stream) -> None:
        self.stream = stream
        self.hasher = hashlib.sha256()

    def write(self, data: bytes) -> int:
        count = self.stream.write(data)
        self.hasher.update(memoryview(data)[:count])
        return count

    def hexdigest(self) -> str:
        return self.hasher.hexdigest()


class RawDatasetWriter:
    """Durably write raw chunks and their exact inventory metadata."""

    def __init__(
        self,
        output_dir: Path,
        *,
        requested_num_instances: int,
        obs_radius: int,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.manifest_path = self.output_dir / ".hydra" / RAW_MANIFEST_FILENAME
        if (
            not isinstance(requested_num_instances, int)
            or isinstance(requested_num_instances, bool)
            or requested_num_instances < 0
        ):
            raise ValueError("requested_num_instances must be a non-negative integer")
        if (
            not isinstance(obs_radius, int)
            or isinstance(obs_radius, bool)
            or obs_radius <= 0
        ):
            raise ValueError("obs_radius must be a positive integer")
        if self.manifest_path.exists():
            raise FileExistsError(
                f"refusing to overwrite existing raw manifest: {self.manifest_path}"
            )
        existing_pickle = next(self.output_dir.rglob("*.pkl"), None)
        if existing_pickle is not None:
            raise FileExistsError(
                f"refusing to append to raw data without a fresh manifest: "
                f"{existing_pickle}"
            )

        self.requested_num_instances = requested_num_instances
        self.obs_radius = obs_radius
        self.files: list[dict] = []
        self.persisted_num_instances = 0
        self.persisted_num_configurations = 0
        self.sealed = False
        self.target_reached = False
        self._write_manifest()

    def _manifest(self) -> dict:
        return {
            "schema_version": RAW_MANIFEST_SCHEMA_VERSION,
            "format": RAW_DATASET_FORMAT,
            "sealed": self.sealed,
            "target_reached": self.target_reached,
            "requested_num_instances": self.requested_num_instances,
            "persisted_num_instances": self.persisted_num_instances,
            "persisted_num_configurations": self.persisted_num_configurations,
            "obs_radius": self.obs_radius,
            "files": self.files,
        }

    def _write_manifest(self) -> None:
        _atomic_write_yaml(self.manifest_path, self._manifest())

    def write_chunk(self, instances: list) -> Path:
        if self.sealed:
            raise RuntimeError("cannot write a chunk after sealing the raw manifest")
        if not isinstance(instances, list) or not instances:
            raise ValueError("a raw chunk must be a non-empty list")
        if self.persisted_num_instances + len(instances) > self.requested_num_instances:
            raise ValueError("raw chunks cannot exceed requested_num_instances")

        num_configurations = 0
        for index, instance in enumerate(instances):
            try:
                num_configurations += len(instance[0])
            except (TypeError, IndexError) as exc:
                raise ValueError(
                    f"raw instance {index} has no sized observation trajectory"
                ) from exc

        filename = f"data_{len(self.files):08d}.pkl"
        path = self.output_dir / filename
        if path.exists():
            raise FileExistsError(f"refusing to overwrite raw chunk: {path}")
        temporary = path.with_name(f".{path.name}.tmp")
        with temporary.open("wb") as stream:
            hashing_stream = _HashingWriter(stream)
            pickle.dump(instances, hashing_stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())
            digest = hashing_stream.hexdigest()
        os.replace(temporary, path)
        _fsync_directory(path.parent)

        stat = path.stat()
        self.files.append(
            {
                "path": filename,
                "num_instances": len(instances),
                "num_configurations": num_configurations,
                "byte_size": stat.st_size,
                "sha256": digest,
            }
        )
        self.persisted_num_instances += len(instances)
        self.persisted_num_configurations += num_configurations
        self._write_manifest()
        return path

    def seal(
        self,
        *,
        expected_num_instances: int,
        expected_num_configurations: int,
    ) -> None:
        if self.sealed:
            raise RuntimeError("raw manifest is already sealed")
        if self.persisted_num_instances != expected_num_instances:
            raise RuntimeError(
                "persisted raw instance count disagrees with collector accounting"
            )
        if self.persisted_num_configurations != expected_num_configurations:
            raise RuntimeError(
                "persisted configuration count disagrees with collector accounting"
            )
        self.target_reached = (
            self.persisted_num_instances == self.requested_num_instances
        )
        self.sealed = True
        self._write_manifest()


@hydra.main(
    version_base=None,
    config_path="conf",
    config_name="collect_expert_trajectories",
)
def main(cfg):
    log_dir = Path(hydra.core.hydra_config.HydraConfig.get()["runtime"]["output_dir"])
    logger.add(log_dir / "collect_expert_trajectories.log")
    if cfg.save_animation:
        (log_dir / "animation").mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(int(cfg.seed))
    expert = instantiate(cfg.expert)
    grid_config_generator = instantiate(cfg.grid_config)
    grid_dict = OmegaConf.to_container(cfg.grid_config, resolve=True)
    candidates = [int(value) for value in grid_dict.get("cands_num_agents", [])]
    targets = build_num_agents_targets(int(cfg.num_samples), candidates)
    stats = defaultdict(_new_agent_stats)
    use_quality_filter = bool(cfg.use_quality_filter)
    max_attempts = None if cfg.max_attempts is None else int(cfg.max_attempts)
    if max_attempts is not None and max_attempts <= 0:
        raise ValueError("max_attempts must be positive or null")
    raw_chunk_size = int(cfg.dataset_size)
    if raw_chunk_size <= 0:
        raise ValueError("dataset_size must be positive")
    raw_writer = RawDatasetWriter(
        log_dir,
        requested_num_instances=int(cfg.num_samples),
        obs_radius=int(grid_dict["obs_radius"]),
    )

    buffered_instances = []
    accepted_total = 0
    configuration_total = 0
    rejected_total = 0
    generation_failures = 0
    attempts_total = 0

    def flush():
        nonlocal buffered_instances
        if not buffered_instances:
            return  # no empty pickle files
        raw_writer.write_chunk(buffered_instances)
        buffered_instances = []

    with tqdm(total=int(cfg.num_samples), dynamic_ncols=True) as progress:
        while accepted_total < int(cfg.num_samples):
            if (
                max_attempts is not None
                and attempts_total + generation_failures >= max_attempts
            ):
                break
            target_num_agents = select_num_agents_for_next_sample(
                cands_num_agents=candidates,
                target_counts=targets,
                accepted_counts={n: stats[n]["accepted"] for n in candidates},
            )
            if target_num_agents is None:
                break
            seed = int(rng.integers(np.iinfo(np.int64).max))
            grid_config = grid_config_generator(seed, num_agents=target_num_agents)
            if grid_config is None:
                generation_failures += 1
                continue

            attempts_total += 1
            env, actions, observations, terminated = run_expert(
                expert,
                grid_config=grid_config,
                animation=bool(cfg.save_animation),
            )
            num_agents = len(observations[0])
            if num_agents != target_num_agents:
                raise RuntimeError(
                    f"generated {num_agents} agents, requested {target_num_agents}"
                )
            agent_stats = stats[num_agents]
            agent_stats["attempts"] += 1
            if not terminated or not all(terminated[-1]):
                continue
            agent_stats["successes"] += 1

            quality = get_solution_quality(actions, observations, terminated)
            accepted = not use_quality_filter or (
                quality["sum_of_costs_subopt"] <= cfg.max_sum_of_costs_subopt
                and quality["makespan_subopt"] <= cfg.max_makespan_subopt
            )
            if not accepted:
                rejected_total += 1
                agent_stats["rejected_by_subopt"] += 1
                continue

            buffered_instances.append((observations, actions, terminated))
            accepted_total += 1
            configuration_total += len(observations)
            agent_stats["accepted"] += 1
            agent_stats["num_data"] += len(observations)
            agent_stats["sum_of_costs_subopt_total"] += quality["sum_of_costs_subopt"]
            agent_stats["makespan_subopt_total"] += quality["makespan_subopt"]
            if cfg.save_animation:
                env.save_animation(log_dir / f"animation/{attempts_total:06d}.svg")
            if len(buffered_instances) >= raw_chunk_size:
                flush()
            progress.update(1)
            progress.set_postfix(
                attempts=attempts_total,
                configs=configuration_total,
                rejected=rejected_total,
                generation_failures=generation_failures,
                refresh=False,
            )

    flush()
    write_solution_quality_csv(log_dir / "solution_quality.csv", stats, candidates)
    raw_writer.seal(
        expected_num_instances=accepted_total,
        expected_num_configurations=configuration_total,
    )
    if accepted_total < int(cfg.num_samples):
        logger.warning(
            f"collected {accepted_total}/{cfg.num_samples} accepted trajectories "
            "before the attempt budget was exhausted"
        )
    logger.info(
        f"collected {accepted_total} trajectories ({configuration_total} configurations); "
        f"quality rejections={rejected_total}, generation failures={generation_failures}"
    )


if __name__ == "__main__":
    main()
