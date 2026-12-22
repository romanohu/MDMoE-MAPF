"""Convert raw expert trajectories into a sampled, chunked PyG dataset."""

from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from joblib import Parallel, delayed, effective_n_jobs
from loguru import logger
from omegaconf import OmegaConf

from moe_mapf.dataset import write_dataset_chunks
from moe_mapf.features import (
    get_pyg_datalist_from_one_instance,
    normalise_channels,
    resolve_communication_radius,
)
from moe_mapf.hydra_run import register_hydra_run_id_resolver
from moe_mapf.raw_sampling import (
    SELECTION_ALGORITHM,
    SELECTION_SCHEMA_VERSION,
    build_raw_selection_plan,
    ensure_fresh_conversion_output,
    iter_selected_raw_batches,
    write_selection_manifest,
)


register_hydra_run_id_resolver()


SELECTION_MANIFEST = "selection_manifest.json"


def _convert_instance(
    instance,
    obs_radius: int,
    communication_radius: float,
    feature_channels: tuple[str, ...],
):
    """Small joblib payload: never captures the complete selection plan."""

    return get_pyg_datalist_from_one_instance(
        instance,
        obs_radius=obs_radius,
        communication_radius=communication_radius,
        feature_channels=feature_channels,
    )


def _convert_instances_bounded(
    instances, obs_radius, communication_radius, channels, n_jobs
):
    """Convert at most one effective worker-width of trajectories at once."""
    width = effective_n_jobs(n_jobs)
    with Parallel(n_jobs=n_jobs, batch_size=1) as executor:
        for start in range(0, len(instances), width):
            results = executor(
                delayed(_convert_instance)(
                    instance, obs_radius, communication_radius, channels
                )
                for instance in instances[start : start + width]
            )
            for graphs in results:
                yield from graphs
            del graphs, results


def _runtime_settings(cfg) -> tuple[int, int]:
    n_jobs = cfg.n_jobs
    if not isinstance(n_jobs, int) or isinstance(n_jobs, bool) or n_jobs == 0:
        raise ValueError("n_jobs must be a non-zero integer")
    chunk_size = cfg.chunk_size
    if (
        not isinstance(chunk_size, int)
        or isinstance(chunk_size, bool)
        or chunk_size <= 0
    ):
        raise ValueError("chunk_size must be a positive integer")
    return n_jobs, chunk_size


@hydra.main(
    version_base=None,
    config_path="conf",
    config_name="convert_to_imitation_dataset",
)
def main(cfg):
    log_dir = Path(HydraConfig.get()["runtime"]["output_dir"])
    ensure_fresh_conversion_output(log_dir, selection_manifest=SELECTION_MANIFEST)
    n_jobs, chunk_size = _runtime_settings(cfg)
    feature_channels = list(normalise_channels(cfg.feature_channels))
    sources = OmegaConf.to_container(cfg.sources, resolve=True)

    plan = build_raw_selection_plan(
        sources=sources,
        seed=cfg.seed,
    )
    obs_radius = plan.obs_radius
    communication_radius = resolve_communication_radius(
        obs_radius, getattr(cfg, "communication_radius", None)
    )
    logger.info(
        "raw selection: "
        f"{plan.selected_num_instances}/{plan.available_num_instances} instances, "
        f"seed={plan.seed}, obs_radius={plan.obs_radius}, "
        f"communication_radius={communication_radius}, "
        f"channels={feature_channels}"
    )
    for source in plan.sources:
        logger.info(
            f"source {source.path}: {source.num_selected}/"
            f"{source.num_available} instances"
        )

    manifest_path = log_dir / SELECTION_MANIFEST
    write_selection_manifest(plan, manifest_path)
    logger.info(f"saved raw selection provenance to {manifest_path}")

    worker_channels = tuple(feature_channels)

    def configurations():
        converted_instances = 0
        for selected_file, raw_batch in iter_selected_raw_batches(plan):
            logger.info(
                f"convert {len(raw_batch)} selected instances from "
                f"{selected_file.inventory.path}"
            )
            converted_instances += len(raw_batch)
            yield from _convert_instances_bounded(
                raw_batch, obs_radius, communication_radius, worker_channels, n_jobs
            )
            del raw_batch
        if converted_instances != plan.selected_num_instances:
            raise RuntimeError(
                "raw selection count changed during conversion: "
                f"converted {converted_instances}, expected "
                f"{plan.selected_num_instances}"
            )

    meta = write_dataset_chunks(
        configurations(),
        out_dir=log_dir,
        obs_radius=plan.obs_radius,
        communication_radius=communication_radius,
        feature_channels=feature_channels,
        chunk_size=chunk_size,
        split_seed=cfg.split_seed,
        val_fraction=cfg.val_fraction,
        extra_metadata={
            "num_trajectories": plan.selected_num_instances,
            "selection_manifest": SELECTION_MANIFEST,
            "sampling": {
                "schema_version": SELECTION_SCHEMA_VERSION,
                "algorithm": SELECTION_ALGORITHM,
                "seed": plan.seed,
                "available_num_instances": plan.available_num_instances,
            },
        },
    )
    logger.info(
        f"done: {meta['num_trajectories']} raw trajectories from "
        f"{meta['num_instances']} unique instances expanded into "
        f"{meta['num_configurations']} configurations in "
        f"{meta['num_chunks']} chunk(s)"
    )


if __name__ == "__main__":
    main()
