"""Configure supervised training, collection callbacks, and epoch scheduling."""

import os
from pathlib import Path

import hydra
import numpy as np
import torch
import wandb
from hydra.utils import call, instantiate
from loguru import logger
from omegaconf import OmegaConf
from torch.utils.data import ConcatDataset
from torch_geometric.nn import summary
from tqdm import tqdm

from moe_mapf.fixed_evaluation import load_fixed_eval_set
from moe_mapf.instance_split import instance_id
from moe_mapf.training_instances import (
    prepare_validation_instances,
)
from moe_mapf.hydra_run import register_hydra_run_id_resolver
from moe_mapf.online_expert import (
    QualityImprovementExpert,
    validate_quality_improvement_config,
)
from moe_mapf.run_planners import run_neural_policy as run_model
from moe_mapf.training_checkpoints import (
    build_jit_trace_data,
    save_checkpoint,
    export_best_jits,
    should_save_epoch_weights,
    validate_save_last_n_epochs,
)
from moe_mapf.training_performance import (
    EpochPerformanceTimer,
    build_optimizer,
    configure_backend,
    configure_model,
    prepare_dataloader,
    resolve_performance,
    validate_performance_config,
)
from moe_mapf.supervised_training import (
    build_amp,
    autocast_context,
    build_dataloader,
    supervision_recommendation,
    EpochMetricAccumulator,
    compute_loss,
    train_one_epoch,
    load_training_datasets,
)
from moe_mapf.training_aggregation import (
    extend_online_supervision,
    training_dataset_size,
    collected_supervision,
    collect_fresh_corrections,
    validate_online_evaluation_start_epoch,
    should_run_online_evaluation,
    rollout_succeeded,
)
from moe_mapf.utils import set_global_seeds


register_hydra_run_id_resolver()


_BACKBONE_SHORTHAND = {
    "ReCATPlanner": "recat",
    "recat": "recat",
    "MAGATPlanner": "magat",
    "magat": "magat",
    "ExpertMoEPlanner": "moe",
}


def _shorthand(backbone: str) -> str:
    """Compact backbone name for run names; unknown ones pass through."""
    return _BACKBONE_SHORTHAND.get(backbone, backbone)


def _dataset_shorthand(name: str) -> str:
    """Drop the feature-channel/size boilerplate from a dataset directory name."""
    return name.replace("_4f_3k", "").replace("_4f", "").replace("_expert_logits", "")


def wandb_identity(cfg) -> tuple[str, list[str]]:
    """Run name and tags describing what this run actually is.

    Timestamps alone make runs impossible to tell apart in the W&B UI once
    there are dozens of them, so the name carries the phase, the backbone and
    the settings that distinguish sibling runs, and the tags carry the same
    facets separately so runs can be filtered by any one of them.
    """
    model_name = str(OmegaConf.select(cfg, "model._target_", default="")).rsplit(
        ".", 1
    )[-1]
    model_type = OmegaConf.select(cfg, "model.model_type", default=None)
    backbone = str(model_type) if model_type else model_name
    oe = cfg.online_evaluation
    quality = bool(
        OmegaConf.select(
            cfg, "online_evaluation.quality_improvement.use", default=False
        )
    )
    pretrained = bool(OmegaConf.select(cfg, "model.fpath", default=None))
    epochs = int(cfg.num_epochs)

    if "moe" in model_name.lower() or "MoE" in model_name:
        phase = "router"
    elif pretrained:
        phase = "ft"
    else:
        phase = "pretrain"

    dataset = OmegaConf.select(cfg, "dataset_dir", default=None)
    dataset_label = (
        Path(dataset if isinstance(dataset, str) else dataset[0]).name
        if dataset
        else "none"
    )
    agents = OmegaConf.select(cfg, "grid_config.cands_num_agents", default=None)
    agent_label = "-".join(str(int(a)) for a in agents) if agents is not None else "?"

    tags = [
        phase,
        f"backbone:{backbone}",
        f"epochs:{epochs}",
        f"lr:{cfg.optimizer.lr:g}",
        f"wd:{cfg.optimizer.weight_decay:g}",
        f"data:{dataset_label}",
        f"agents:{agent_label}",
    ]
    if bool(oe.use):
        tags.append(f"oe:{int(oe.every_epoch)}ep")
    if bool(
        OmegaConf.select(cfg, "online_evaluation.dataset_aggregation", default=False)
    ):
        tags.append("dagger")
    if quality:
        tags.append("quality")

    parts = [
        phase,
        _shorthand(backbone),
        _dataset_shorthand(dataset_label),
        f"e{epochs}",
        f"wd{cfg.optimizer.weight_decay:g}",
    ]
    if phase != "pretrain":
        parts.insert(3, f"lr{cfg.optimizer.lr:g}")
    if quality:
        parts.append("q")
    name = "_".join(str(part) for part in parts)
    return name, tags


def wandb_row(stats):
    return dict(stats)


def initial_wandb_row(stats):
    """Drop best-metric placeholders that carry no meaning before epoch 1.

    ``loss/best`` starts at infinity and the accuracy/success bests start at
    zero, so logging them at step 0 puts an artificial point far below the real
    range and flattens every best-metric chart.
    """
    return {
        key: value
        for key, value in wandb_row(stats).items()
        if not key.endswith("/best")
    }


@hydra.main(version_base=None, config_path="conf", config_name="train")
def main(cfg):
    save_last_n_epochs = validate_save_last_n_epochs(
        cfg.checkpoint.save_last_n_epochs
    )
    online_start_epoch = validate_online_evaluation_start_epoch(
        cfg.online_evaluation.start_epoch
    )
    validate_quality_improvement_config(cfg)
    performance_request = validate_performance_config(cfg.performance)
    log_dir = Path(hydra.core.hydra_config.HydraConfig.get()["runtime"]["output_dir"])
    os.environ["WANDB_SILENT"] = "true"
    run_name, run_tags = wandb_identity(cfg)
    wandb_run = wandb.init(
        project=cfg.project,
        dir=log_dir,
        name=f"{run_name}__{str(log_dir).split('/')[-1]}",
        tags=run_tags,
        mode="online" if cfg.wandb else "disabled",
        config=OmegaConf.to_container(cfg, resolve=True),
    )
    set_global_seeds(cfg.seed)
    logger.info(f"mode={cfg.mode.name}, device={cfg.device}, logdir={log_dir}")
    amp = build_amp(cfg, cfg.device)
    logger.info(
        "AMP "
        + (
            f"enabled ({amp['dtype']}, GradScaler={amp['scaler'].is_enabled()})"
            if amp["enabled"]
            else "disabled"
        )
    )
    if cfg.save_animation:
        (log_dir / "animation").mkdir(parents=True, exist_ok=True)

    # dataset (one or more roots or registered chunk files) + metadata
    pyg_dataset_oe = []  # DAgger online-aggregated data (kept in RAM in both paths)
    streaming = bool(cfg.data.streaming)
    dataset_train, dataset_val, sample, meta, training_ids, heldout_ids = (
        load_training_datasets(cfg, pyg_dataset_oe)
    )
    assignments = meta["split"]["assignments"]
    training_ids.update(key for key, value in assignments.items() if value == "train")
    heldout_ids.update(key for key, value in assignments.items() if value == "val")
    for fixed_path in cfg.data.heldout_fixed_sets:
        for entry in load_fixed_eval_set(Path(fixed_path)).instances:
            grid = entry.scenario.grid_config
            heldout_ids.add(instance_id(grid.map, grid.agents_xy, grid.targets_xy))
    if heldout_ids.intersection(training_ids):
        raise ValueError("declared held-out instance occurs in training data")
    dataloader_train = build_dataloader(
        cfg.dataloader, dataset_train,
        device=cfg.device, train=True, streaming=streaming,
    )
    dataloader_val = build_dataloader(
        cfg.dataloader, dataset_val,
        device=cfg.device, train=False, streaming=streaming,
    )

    masked_base = hasattr(sample, "loss_mask")
    # Newer conversions carry target_vec for temperature-aware models, while
    # older datasets do not; online samples must match the base schema.
    target_vec_base = hasattr(sample, "target_vec")
    obs_radius = meta["obs_radius"]
    communication_radius = float(meta["communication_radius"])
    feature_channels = list(meta["feature_channels"])
    cfg.obs_radius = obs_radius
    cfg.communication_radius = communication_radius
    cfg.feature_channels = feature_channels
    hydra_config_path = log_dir / ".hydra" / "config.yaml"
    hydra_config_path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, hydra_config_path)
    if cfg.wandb and wandb_run is not None:
        wandb.config.update(
            {"communication_radius": communication_radius},
            allow_val_change=True,
        )
    logger.info(
        f"obs_radius={obs_radius}, communication_radius={communication_radius}, "
        f"feature_channels={feature_channels}"
    )
    logger.info(
        "dataloader: "
        f"batch_size={dataloader_train.batch_size}, "
        f"workers={dataloader_train.num_workers}, "
        f"pin_memory={dataloader_train.pin_memory}, "
        f"persistent_workers={dataloader_train.persistent_workers}"
    )
    recommendation = supervision_recommendation(meta, dataloader_train.batch_size)
    if recommendation is not None:
        logger.info(
            "supervision: "
            f"fraction={recommendation['supervised_fraction']:.6f}, "
            f"recommended_batch_size={recommendation['recommended_batch_size']}, "
            f"configured_batch_size={recommendation['configured_batch_size']}, "
            f"matches_recommendation={recommendation['matches_recommendation']}"
        )

    # model
    model = instantiate(cfg.model).to(cfg.device)
    jit_trace_data = build_jit_trace_data(sample)
    performance = resolve_performance(
        performance_request,
        device=cfg.device,
        model=model,
        optimizer_target=str(cfg.optimizer._target_),
        pin_memory=dataloader_train.pin_memory,
        compile_enabled=cfg.compile,
    )
    configure_backend(performance)
    model = configure_model(model, performance)
    logger.info(f"performance={performance}")
    epoch_performance_timer = EpochPerformanceTimer(performance)

    def prepared_loader(loader_cfg, dataset, *, train, streaming):
        raw = build_dataloader(
            loader_cfg,
            dataset,
            device=cfg.device,
            train=train,
            streaming=streaming,
        )
        return prepare_dataloader(raw, performance)

    dataloader_train = prepare_dataloader(dataloader_train, performance)
    dataloader_val = prepare_dataloader(dataloader_val, performance)
    print(summary(model, sample.clone().to(cfg.device)))
    if cfg.compile:
        model = torch.compile(model)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = build_optimizer(cfg.optimizer, trainable, performance)
    scheduler = call(cfg.scheduler, optimizer)
    quality_cfg = cfg.online_evaluation.quality_improvement
    quality_expert = (
        QualityImprovementExpert(
            buffer=float(quality_cfg.buffer),
            period=int(quality_cfg.period),
            max_instances=int(quality_cfg.max_instances),
            activate_after_success_rate=float(quality_cfg.activate_after_success_rate),
        )
        if bool(quality_cfg.use)
        else None
    )
    # A masked base set needs its corrections masked too, or a batch cannot
    # collate the two.  Identity when the dataset carries no supervision.
    _mask_collected = collected_supervision(meta, cfg.seed)

    def mask_collected(samples):
        if _mask_collected is not None:
            _mask_collected(samples)
        return samples

    grid_config_generator = instantiate(cfg.grid_config)
    expert = None  # built lazily only when DAgger aggregation needs it
    oe = cfg.online_evaluation
    validation_grid_configs = []

    def register_training_samples(samples):
        for graph in samples:
            root = graph.parent_instance_id
            if root in heldout_ids or graph.instance_id in heldout_ids:
                raise ValueError("online correction conflicts with held-out instance")
            if assignments.get(root, "train") != "train":
                raise ValueError("online correction has conflicting split membership")
            assignments[root] = "train"
            if streaming:
                dataset_train.split_assignments[root] = "train"

    def online_evaluation_due(epoch: int) -> bool:
        return should_run_online_evaluation(
            enabled=bool(oe.use),
            epoch=epoch,
            start_epoch=online_start_epoch,
            every_epoch=int(oe.every_epoch),
        )

    stats = {"loss/best": np.inf, "acc/best": 0.0, "success/best": 0.0}
    loader_dataset = dataset_train
    if oe.use:
        validation_grid_configs = prepare_validation_instances(
            grid_config_generator, count=int(oe.num_samples), seed=int(cfg.seed),
            excluded_ids=training_ids | heldout_ids,
        )
        heldout_ids.update(
            instance_id(grid.map, grid.agents_xy, grid.targets_xy)
            for grid in validation_grid_configs
        )

    stats["dataset_size/train"] = training_dataset_size(
        meta,
        dataloader_train,
        pyg_dataset_oe,
        streaming=streaming,
    )
    wandb.log(
        {
            **initial_wandb_row(stats),
            "completed_epoch": 0,
        },
        step=0,
        commit=True,
    )

    def step_train(epoch):
        stats.update(
            train_one_epoch(
                cfg=cfg,
                model=model,
                dataloader_train=dataloader_train,
                optimizer=optimizer,
                amp=amp,
                performance_timer=epoch_performance_timer,
            )
        )

    @torch.inference_mode()
    def step_val():
        model.eval()
        metrics = EpochMetricAccumulator()
        for batch in tqdm(dataloader_val, desc="val", leave=False):
            with autocast_context(amp):
                logits, loss, _ = compute_loss(cfg, model, batch)
            metrics.update(
                logits,
                batch.y,
                loss,
                loss_mask=getattr(batch, "loss_mask", None),
            )
        stats["loss/val"], stats["acc/val"] = metrics.compute()
        if metrics.has_loss_mask:
            stats["acc/all_val"] = metrics.compute_all_accuracy()

    def step_online_evaluation(epoch):
        if not online_evaluation_due(epoch):
            return
        model.eval()
        nonlocal dataloader_train, expert, loader_dataset
        previous_validation_success = stats.get("success/val")
        validation_successes = 0
        for i, grid_config in enumerate(validation_grid_configs):
            env, _, _, terms = run_model(model, grid_config, **oe.run_model)
            validation_successes += int(rollout_succeeded(terms))
            if cfg.save_animation:
                env.save_animation(log_dir / f"animation/epoch_{epoch:06d}_{i:06d}.svg")
        stats["success/val"] = (
            validation_successes / len(validation_grid_configs)
            if validation_grid_configs else 0.0
        )
        for key in [
            "num_evaluated",
            "num_generation_failure",
            "num_model_success",
            "num_model_failure",
            "num_expert_success",
            "num_expert_failure",
            "num_new_instances",
            "num_new_configurations",
            "num_quality_instances",
            "num_quality_configurations",
            "num_quality_reference_failure",
        ]:
            stats[f"oe/{key}"] = 0
        stats["oe/success_rate"] = 0.0
        if quality_expert is not None and quality_expert.begin_round(
            previous_validation_success
        ):
            logger.info(
                "online expert: enabling quality improvement "
                f"(success rate {stats.get('success/val')})"
            )
        stats["oe/quality_active"] = float(
            quality_expert is not None and quality_expert.active
        )
        if oe.dataset_aggregation and expert is None:
            expert = instantiate(cfg.expert)

        def quality_sink(pyg_data):
            register_training_samples(pyg_data)
            mask_collected(pyg_data)
            extend_online_supervision(
                pyg_dataset_oe,
                pyg_data,
                masked_base=masked_base,
                target_vec_base=target_vec_base,
            )

        def failure_sink(pyg_data):
            register_training_samples(pyg_data)
            mask_collected(pyg_data)
            extend_online_supervision(
                pyg_dataset_oe, pyg_data,
                masked_base=masked_base, target_vec_base=target_vec_base,
            )

        collect_fresh_corrections(
            model=model, expert=expert,
            grid_config_generator=grid_config_generator,
            online_evaluation=oe, quality_expert=quality_expert,
            obs_radius=obs_radius,
            communication_radius=communication_radius,
            feature_channels=feature_channels, heldout_ids=heldout_ids,
            stats=stats, quality_sink=quality_sink, failure_sink=failure_sink,
        )

        # Worker processes receive their own copy of the live DAgger list.
        # Rebuild after actual growth so both RAM and persistent streaming
        # workers observe the newly aggregated configurations exactly once.
        if stats["oe/num_new_configurations"]:
            loader_dataset = (
                dataset_train
                if streaming
                else ConcatDataset([dataset_train, pyg_dataset_oe])
            )
            dataloader_train = prepared_loader(
                cfg.dataloader,
                loader_dataset,
                train=True,
                streaming=streaming,
            )
        stats["dataset_size/train"] = training_dataset_size(
            meta,
            dataloader_train,
            pyg_dataset_oe,
            streaming=streaming,
        )

    @torch.no_grad()
    def update_best():
        model.eval()
        for metric, better in [
            ("loss", lambda a, b: a < b),
            ("acc", lambda a, b: a > b),
            ("success", lambda a, b: a > b),
        ]:
            cur = stats.get(f"{metric}/val")
            if cur is None or not better(cur, stats[f"{metric}/best"]):
                continue
            stats[f"{metric}/best"] = cur
            save_checkpoint(model, log_dir / f"{metric}_best.pt")

    logger.info(f"start training for {cfg.num_epochs} epochs")
    for epoch in tqdm(range(1, cfg.num_epochs + 1), desc="epochs"):
        epoch_performance_timer.begin_epoch()
        if streaming:
            dataset_train.set_epoch(epoch)
            dataset_val.set_epoch(epoch)
        with epoch_performance_timer.phase("train"):
            step_train(epoch)
        with epoch_performance_timer.phase("val"):
            step_val()
        if online_evaluation_due(epoch):
            with epoch_performance_timer.phase("online_eval"):
                step_online_evaluation(epoch)
        else:
            step_online_evaluation(epoch)
        scheduler.step()
        update_best()
        if should_save_epoch_weights(
            epoch, cfg.num_epochs, save_last_n_epochs
        ):
            with epoch_performance_timer.phase("checkpoint"):
                save_checkpoint(model, log_dir / f"epoch_{epoch}.pt")
        performance_metrics = epoch_performance_timer.finish_epoch()
        wandb.log(
            {
                **wandb_row(stats),
                **performance_metrics,
                "completed_epoch": epoch,
            },
            step=epoch,
            commit=True,
        )
    # Tracing reconstructs a CPU copy and is intentionally outside the epoch
    # loop: best-checkpoint updates no longer stall CUDA training.
    export_best_jits(model, log_dir, jit_trace_data)
    logger.info(f"saved results in {log_dir}")
    wandb.finish()


if __name__ == "__main__":
    main()
