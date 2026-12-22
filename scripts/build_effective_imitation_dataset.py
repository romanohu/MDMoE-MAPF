"""Build a goal-stay-masked copy of an imitation dataset."""

from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from loguru import logger

from moe_mapf.hydra_run import register_hydra_run_id_resolver
from moe_mapf.supervision import build_effective_dataset


register_hydra_run_id_resolver()


@hydra.main(
    version_base=None,
    config_path="conf",
    config_name="build_effective_imitation_dataset",
)
def main(cfg):
    if cfg.base_dataset_dir is None:
        raise ValueError("base_dataset_dir must be provided")

    out_dir = Path(HydraConfig.get()["runtime"]["output_dir"])
    meta = build_effective_dataset(
        cfg.base_dataset_dir,
        out_dir,
        keep_ratio=cfg.goal_stay_keep_ratio,
        mask_seed=cfg.mask_seed,
        chunk_size=cfg.chunk_size,
    )
    supervision = meta["supervision"]
    logger.info(
        "effective dataset: "
        f"{supervision['num_supervised_labels']}/"
        f"{supervision['num_raw_labels']} supervised labels, "
        f"configurations={meta['num_configurations']}"
    )


if __name__ == "__main__":
    main()
