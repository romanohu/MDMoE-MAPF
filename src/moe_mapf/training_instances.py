"""Fixed validation populations and held-out-safe online lineage."""

import numpy as np
from pogema import GridConfig

from moe_mapf.fixed_evaluation import realize_scenario
from moe_mapf.instance_split import instance_id, instance_id_from_observations


def prepare_validation_instances(
    template_factory, *, count, seed, excluded_ids
) -> list[GridConfig]:
    """Materialize unique scenarios using a local RNG, once per training run."""
    rng = np.random.default_rng(seed)
    seen = set(excluded_ids)
    configs = []
    for _ in range(max(100, count * 100)):
        if len(configs) == count:
            return configs
        template = template_factory(int(rng.integers(np.iinfo(np.int64).max)))
        if template is None:
            continue
        config = realize_scenario(
            template, horizon=int(template.max_episode_steps)
        ).grid_config
        key = instance_id(config.map, config.agents_xy, config.targets_xy)
        if key not in seen:
            seen.add(key)
            configs.append(config)
            if len(configs) == count:
                return configs
    raise ValueError(f"could not generate {count} distinct validation instances")


def eligible_training_instance(
    observations, obs_radius, *, parent_instance_id, heldout_ids
) -> bool:
    """Reject corrections of held-out roots and corrections matching held-out starts."""
    return (
        parent_instance_id not in heldout_ids
        and instance_id_from_observations(observations, obs_radius) not in heldout_ids
    )
