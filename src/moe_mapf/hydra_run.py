"""Shared OmegaConf resolvers for collision-resistant Hydra run paths."""

import secrets

from omegaconf import OmegaConf

RUN_ID_RESOLVER = "moe_mapf_run_id"


def register_hydra_run_id_resolver() -> None:
    if not OmegaConf.has_resolver(RUN_ID_RESOLVER):
        OmegaConf.register_new_resolver(
            RUN_ID_RESOLVER,
            lambda: secrets.token_hex(4),
            use_cache=True,
        )
