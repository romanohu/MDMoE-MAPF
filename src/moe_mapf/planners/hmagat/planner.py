"""Stateful Pogema inference adapter for official HMAGAT."""

from pathlib import Path

import numpy as np
import torch

from moe_mapf.planners.grid_utils import read_global_mapf_state
from moe_mapf.planners.hmagat.checkpoint import (
    load_hmagat_temperature_checkpoint,
    load_official_hmagat_checkpoint,
)
from moe_mapf.planners.hmagat.features import (
    HMAGAT_COMMUNICATION_RADIUS,
    HMAGAT_OBS_RADIUS,
    build_hmagat_hypergraph,
)
from moe_mapf.planners.hmagat.hypergraph import KMeansHyperedgeGenerator
from moe_mapf.planners.hmagat.model import HMAGAT_ACTIONS
from moe_mapf.planners.hmagat.temperature import (
    HMAGAT_TEMPERATURE_EMBEDDING,
    TemperatureScaledHMAGAT,
)
from moe_mapf.planners.hmagat.observation import magat_plus_distance_tables
from moe_mapf.planners.pibt import build_pibt_action_selector


class HMAGATPlanner:
    """Official HMAGAT policy with episode-local sampling and feature caches."""

    def __init__(
        self,
        fpath: str | Path,
        device: str = "cpu",
        sampling: str = "probabilistic",
        sampling_temperature: float = 1.0,
        seed: int = 42,
        collision_shielding: str = "pibt",
        temperature_fpath: str | Path | None = None,
        temperature_min: float = 0.5,
        temperature_max: float = 0.9,
        temperature_embedding_size: int = HMAGAT_TEMPERATURE_EMBEDDING,
        hypergraph_comm_radius: float = HMAGAT_COMMUNICATION_RADIUS,
        hypergraph_initial_colour_fraction: float = 0.1,
        hypergraph_final_colour_fraction: float = 0.1,
        hypergraph_num_updates: int = 10,
        hypergraph_wait_one: bool = True,
    ) -> None:
        if sampling not in {"probabilistic", "deterministic"}:
            raise ValueError(
                "HMAGAT sampling must be 'probabilistic' or 'deterministic'"
            )
        if sampling == "probabilistic" and (
            not np.isfinite(sampling_temperature) or sampling_temperature <= 0
        ):
            raise ValueError("HMAGAT sampling_temperature must be finite and positive")

        network = load_official_hmagat_checkpoint(fpath, device=device)
        if temperature_fpath is not None:
            actor = load_hmagat_temperature_checkpoint(
                temperature_fpath,
                device=device,
                embedding_size=temperature_embedding_size,
                min_value=temperature_min,
                max_value=temperature_max,
            )
            network = TemperatureScaledHMAGAT(network, actor).eval()
        self._network = network

        try:
            self._device = next(self._network.parameters()).device
        except StopIteration as error:
            raise ValueError("HMAGAT network must contain parameters") from error

        self._sampling = sampling
        self._sampling_temperature = sampling_temperature
        self._fallback_seed = int(seed)
        self._rng = np.random.default_rng(self._fallback_seed)
        self._pibt_selector = build_pibt_action_selector(
            collision_shielding=collision_shielding,
            sampling=sampling,
            sampling_temperature=sampling_temperature,
            seed=self._fallback_seed,
        )

        self._hyperedge_options = dict(
            comm_radius=hypergraph_comm_radius,
            initial_colour_fraction=hypergraph_initial_colour_fraction,
            final_colour_fraction=hypergraph_final_colour_fraction,
            num_updates=hypergraph_num_updates,
            wait_one=hypergraph_wait_one,
        )
        self._hyperedge_generator: KMeansHyperedgeGenerator | None = None
        self._agent_count: int | None = None
        self._obstacles: np.ndarray | None = None
        self._targets: np.ndarray | None = None
        self._distance_tables: np.ndarray | None = None

    def reset_states(self, env=None) -> None:
        """Reset local episode state without reloading the network."""
        seed = _episode_seed(env)
        episode_seed = self._fallback_seed if seed is None else seed
        self._rng = np.random.default_rng(episode_seed)
        # The hypergraph colouring depends on the map, so it is rebuilt lazily
        # on the first act() of the episode.
        self._hyperedge_generator = KMeansHyperedgeGenerator(
            seed=episode_seed, **self._hyperedge_options
        )
        self._agent_count = None
        self._obstacles = None
        self._targets = None
        self._distance_tables = None
        if self._pibt_selector is not None:
            self._pibt_selector.reset(env)

    def act(self, observations) -> list[int]:
        """Return one HMAGAT action index for every observation."""
        if not observations:
            raise ValueError("HMAGAT requires non-empty observations")
        if self._hyperedge_generator is None:
            raise RuntimeError("reset_states must be called before act")

        agent_count = len(observations)
        if self._agent_count is None:
            self._agent_count = agent_count
        elif agent_count != self._agent_count:
            raise ValueError(
                "HMAGAT agent count changed during episode: "
                f"expected {self._agent_count}, received {agent_count}"
            )

        obstacles, _, targets = read_global_mapf_state(observations)
        if self._obstacles is None:
            self._obstacles = obstacles.copy()
            self._hyperedge_generator.reset(obstacles, padding=HMAGAT_OBS_RADIUS)
        elif not np.array_equal(obstacles, self._obstacles):
            raise ValueError("HMAGAT obstacle map changed during an episode")

        if self._targets is None or not np.array_equal(targets, self._targets):
            self._distance_tables = magat_plus_distance_tables(obstacles, targets)
            self._targets = targets.copy()
        assert self._distance_tables is not None

        hypergraph = build_hmagat_hypergraph(
            observations,
            hyperedge_generator=self._hyperedge_generator,
            distance_tables=self._distance_tables,
        ).to(self._device)
        with torch.no_grad():
            logits = self._network(hypergraph.x, hypergraph)
        logits = _validated_logits(logits, agent_count)

        if self._pibt_selector is not None:
            return self._pibt_selector.select(logits, observations)
        if self._sampling == "deterministic":
            return [int(action) for action in logits.argmax(dim=1).cpu().tolist()]
        return _sample_actions(logits, self._sampling_temperature, self._rng)


def _episode_seed(env) -> int | None:
    if env is None:
        return None

    pending = [env]
    visited: set[int] = set()
    while pending:
        candidate = pending.pop()
        candidate_id = id(candidate)
        if candidate_id in visited:
            continue
        visited.add(candidate_id)
        grid_config = getattr(candidate, "grid_config", None)
        if grid_config is not None and hasattr(grid_config, "seed"):
            seed = grid_config.seed
            if seed is not None:
                return int(seed)
        for attribute in ("unwrapped", "env"):
            wrapped = getattr(candidate, attribute, None)
            if wrapped is not None:
                pending.append(wrapped)
    return None


def _validated_logits(logits: object, agent_count: int) -> torch.Tensor:
    if not isinstance(logits, torch.Tensor):
        raise ValueError("HMAGAT network logits must be a torch.Tensor")
    if logits.shape != (agent_count, HMAGAT_ACTIONS):
        raise ValueError(
            "HMAGAT network logits must have shape "
            f"[{agent_count}, {HMAGAT_ACTIONS}], got {tuple(logits.shape)}"
        )
    if not torch.isfinite(logits).all():
        raise ValueError("HMAGAT network logits must be finite")
    return logits


def _sample_actions(
    logits: torch.Tensor,
    temperature: float,
    rng: np.random.Generator,
) -> list[int]:
    centered_logits = logits - logits.max(dim=1, keepdim=True).values
    probabilities = torch.exp(centered_logits / temperature)
    probabilities = probabilities / probabilities.sum(dim=1, keepdim=True)
    probability_rows = probabilities.detach().cpu().numpy()
    actions = []
    for row in probability_rows:
        normalized_row = row / row.sum()
        actions.append(int(rng.choice(HMAGAT_ACTIONS, p=normalized_row)))
    return actions
