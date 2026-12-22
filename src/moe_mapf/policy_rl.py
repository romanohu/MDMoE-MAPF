from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from numbers import Real

import torch
from pogema import GridConfig, pogema_v0
from torch_geometric.data import Batch, Data

from moe_mapf.inference import NeuralPlanner
from moe_mapf.planners.grid_utils import read_global_mapf_state
from moe_mapf.planners.pibt import PIBTRankingTrace
from moe_mapf.planners.pibt.mapf_utils import get_neighbors


_NUM_ACTIONS = 5


@dataclass(frozen=True)
class RankingBatch:
    action_order: torch.Tensor
    legal_lengths: torch.Tensor
    prefix_lengths: torch.Tensor

    def __post_init__(self) -> None:
        tensors = (self.action_order, self.legal_lengths, self.prefix_lengths)
        if not all(isinstance(tensor, torch.Tensor) for tensor in tensors):
            raise ValueError("ranking tensors must be torch tensors")
        if not all(tensor.dtype == torch.long for tensor in tensors):
            raise ValueError("ranking tensors must use torch.long dtype")
        if not all(tensor.device == self.action_order.device for tensor in tensors):
            raise ValueError("ranking tensors must share a device")

        num_agents = self.action_order.shape[0] if self.action_order.ndim == 2 else -1
        if self.action_order.ndim != 2 or self.action_order.shape[1] != _NUM_ACTIONS:
            raise ValueError("action_order must have shape [N, 5]")
        if self.legal_lengths.shape != (num_agents,):
            raise ValueError("legal_lengths must have shape [N]")
        if self.prefix_lengths.shape != (num_agents,):
            raise ValueError("prefix_lengths must have shape [N]")
        if torch.any((self.legal_lengths < 1) | (self.legal_lengths > _NUM_ACTIONS)):
            raise ValueError("legal_lengths must be in [1, 5]")
        if torch.any((self.prefix_lengths < 1) | (self.prefix_lengths > self.legal_lengths)):
            raise ValueError("prefix_lengths must be in [1, legal_length]")

        positions = torch.arange(_NUM_ACTIONS, device=self.action_order.device)
        legal_positions = positions.unsqueeze(0) < self.legal_lengths.unsqueeze(1)
        if torch.any(self.action_order[~legal_positions] != -1):
            raise ValueError("action_order must be padded with -1 after legal actions")

        legal_actions = self.action_order[legal_positions]
        if torch.any((legal_actions < 0) | (legal_actions >= _NUM_ACTIONS)):
            raise ValueError("legal action IDs must be in [0, 5)")
        for actions, action_count_tensor in zip(
            self.action_order, self.legal_lengths, strict=True
        ):
            action_count = int(action_count_tensor.item())
            if torch.unique(actions[:action_count]).numel() != action_count:
                raise ValueError("legal action IDs must be unique per agent")


@dataclass(frozen=True)
class PolicyRolloutStep:
    graph: Data
    ranking: RankingBatch | None
    old_log_probs: torch.Tensor
    reference_logits: torch.Tensor
    actions: torch.Tensor | None = None
    likelihood_mode: str = "pibt_prefix"


@dataclass(frozen=True)
class PolicyRollout:
    steps: tuple[PolicyRolloutStep, ...]
    success: bool
    num_steps: int
    final_on_goal_fraction: float
    score: float
    decision_count: int
    advantage: float = 0.0


@dataclass(frozen=True)
class PolicyRolloutGroup:
    rollouts: tuple[PolicyRollout, ...]


def validate_likelihood_mode(mode: str) -> str:
    if not isinstance(mode, str) or mode not in ("pibt_prefix", "categorical"):
        raise ValueError("likelihood_mode must be 'pibt_prefix' or 'categorical'")
    return mode


def _validate_action_logits(logits, name: str) -> None:
    if not isinstance(logits, torch.Tensor) or logits.ndim != 2 or logits.shape[1] != 5:
        raise ValueError(f"{name} must have shape [N, 5]")
    if not torch.is_floating_point(logits) or not torch.isfinite(logits).all():
        raise ValueError(f"{name} must be finite floating-point values")


def _validate_categorical_actions(actions, num_agents: int) -> None:
    if not isinstance(actions, torch.Tensor) or actions.shape != (num_agents,):
        raise ValueError("actions must have shape [N]")
    if actions.dtype != torch.long:
        raise ValueError("actions must use torch.long dtype")
    if torch.any((actions < 0) | (actions >= 5)):
        raise ValueError("actions must be in [0, 5)")


def _categorical_log_distribution(logits, sampling_temperature):
    _validate_action_logits(logits, "logits")
    temperature = _validated_positive_temperature(sampling_temperature)
    result = torch.log_softmax(logits.float() / temperature, dim=-1)
    _require_finite(("categorical log probabilities", result))
    return result


def categorical_action_log_probs(
    logits: torch.Tensor,
    actions: torch.Tensor,
    sampling_temperature: float,
) -> torch.Tensor:
    log_probs = _categorical_log_distribution(logits, sampling_temperature)
    _validate_categorical_actions(actions, logits.shape[0])
    return log_probs.gather(1, actions.to(logits.device).unsqueeze(1)).squeeze(1)


def categorical_policy_stats(
    logits: torch.Tensor,
    reference_logits: torch.Tensor,
    sampling_temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_action_logits(logits, "logits")
    _validate_action_logits(reference_logits, "reference_logits")
    if logits.shape != reference_logits.shape or logits.device != reference_logits.device:
        raise ValueError("logits and reference_logits must share shape and device")
    current = _categorical_log_distribution(logits, sampling_temperature)
    reference = _categorical_log_distribution(reference_logits, sampling_temperature)
    kl = (reference.exp() * (reference - current)).sum(-1)
    entropy = -(current.exp() * current).sum(-1)
    return kl, entropy


def ranking_batch_from_trace(
    trace: Sequence[PIBTRankingTrace], num_agents: int
) -> RankingBatch:
    if isinstance(num_agents, bool) or not isinstance(num_agents, int) or num_agents < 0:
        raise ValueError("num_agents must be a non-negative integer")
    if not all(isinstance(item, PIBTRankingTrace) for item in trace):
        raise ValueError("trace must contain PIBTRankingTrace values")

    sorted_trace = sorted(trace, key=lambda item: item.agent_id)
    if [item.agent_id for item in sorted_trace] != list(range(num_agents)):
        raise ValueError("trace must contain exactly one entry for every agent ID")

    action_order = torch.full((num_agents, _NUM_ACTIONS), -1, dtype=torch.long)
    legal_lengths = torch.empty(num_agents, dtype=torch.long)
    prefix_lengths = torch.empty(num_agents, dtype=torch.long)
    for agent_id, item in enumerate(sorted_trace):
        if len(item.action_order) > _NUM_ACTIONS:
            raise ValueError("trace action_order cannot contain more than five actions")
        action_order[agent_id, : len(item.action_order)] = torch.tensor(
            item.action_order, dtype=torch.long
        )
        legal_lengths[agent_id] = len(item.action_order)
        prefix_lengths[agent_id] = item.prefix_length

    return RankingBatch(action_order, legal_lengths, prefix_lengths)


def plackett_luce_prefix_log_probs(
    logits: torch.Tensor,
    ranking: RankingBatch,
    sampling_temperature: float,
) -> torch.Tensor:
    _validate_logits(logits, ranking, "logits")
    temperature = _validated_positive_temperature(sampling_temperature)

    action_order, legal_lengths, prefix_lengths = _ranking_tensors_on(
        ranking, logits.device
    )
    positions = torch.arange(_NUM_ACTIONS, device=logits.device)
    legal_positions = positions.unsqueeze(0) < legal_lengths.unsqueeze(1)
    safe_action_order = action_order.clamp_min(0)
    ordered_logits = (logits / temperature).gather(1, safe_action_order)
    ordered_logits = ordered_logits.masked_fill(~legal_positions, -torch.inf)
    denominators = torch.logcumsumexp(ordered_logits.flip(-1), dim=-1).flip(-1)
    terms = ordered_logits - denominators
    prefix_mask = positions.unsqueeze(0) < prefix_lengths.unsqueeze(1)
    return torch.where(prefix_mask, terms, 0.0).sum(dim=-1)


def legal_policy_stats(
    logits: torch.Tensor,
    reference_logits: torch.Tensor,
    ranking: RankingBatch,
    sampling_temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_logits(logits, ranking, "logits")
    _validate_logits(reference_logits, ranking, "reference_logits")
    if reference_logits.device != logits.device:
        raise ValueError("logits and reference_logits must share a device")
    temperature = _validated_positive_temperature(sampling_temperature)

    action_order, legal_lengths, _ = _ranking_tensors_on(ranking, logits.device)
    legal_mask = _legal_action_mask(action_order, legal_lengths, logits)
    current_log_prob = torch.log_softmax(
        (logits / temperature).to(torch.float32).masked_fill(~legal_mask, -torch.inf),
        dim=-1,
    ).masked_fill(~legal_mask, 0.0)
    reference_log_prob = torch.log_softmax(
        (reference_logits / temperature)
        .to(torch.float32)
        .masked_fill(~legal_mask, -torch.inf),
        dim=-1,
    ).masked_fill(~legal_mask, 0.0)
    current_prob = current_log_prob.exp().masked_fill(~legal_mask, 0.0)
    reference_prob = reference_log_prob.exp().masked_fill(~legal_mask, 0.0)
    kl = (reference_prob * (reference_log_prob - current_log_prob)).sum(dim=-1)
    entropy = -(current_prob * current_log_prob).sum(dim=-1)
    return kl, entropy


def terminal_team_score(
    success: bool,
    steps: int,
    max_steps: int,
    final_on_goal_fraction: float,
    tie_break_scale: float,
) -> float:
    if not isinstance(success, bool):
        raise ValueError("success must be a boolean")
    if (
        isinstance(steps, bool)
        or not isinstance(steps, int)
        or isinstance(max_steps, bool)
        or not isinstance(max_steps, int)
        or max_steps <= 0
        or not 0 <= steps <= max_steps
    ):
        raise ValueError("steps must be in [0, max_steps] with positive max_steps")
    _validate_unit_interval(final_on_goal_fraction, "final_on_goal_fraction", closed=True)
    _validate_unit_interval(tie_break_scale, "tie_break_scale", closed=False)

    if success:
        return 1.0 + tie_break_scale * (1.0 - steps / max_steps)
    return -1.0 + tie_break_scale * final_on_goal_fraction


def group_relative_advantages(scores: torch.Tensor) -> torch.Tensor:
    if not isinstance(scores, torch.Tensor) or scores.ndim != 1:
        raise ValueError("scores must be a one-dimensional tensor")
    if not torch.is_floating_point(scores):
        raise ValueError("scores must use a floating-point dtype")
    if scores.numel() == 0:
        return torch.zeros_like(scores)

    standard_deviation = scores.std(unbiased=False)
    if not torch.isfinite(standard_deviation) or standard_deviation <= 1e-8:
        return torch.zeros_like(scores)
    return (scores - scores.mean()) / standard_deviation


def _grid_config_with_episode_limit(
    grid_config: GridConfig,
    max_episode_steps: int | None,
) -> tuple[GridConfig, int]:
    limit = (
        grid_config.max_episode_steps
        if max_episode_steps is None
        else max_episode_steps
    )
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("max_episode_steps must be a positive integer")
    return grid_config.model_copy(update={"max_episode_steps": limit}), limit


def _legal_ranking_from_observations(observations, moves) -> RankingBatch:
    obstacles, positions, _ = read_global_mapf_state(observations)
    action_order = torch.full(
        (len(positions), _NUM_ACTIONS),
        -1,
        dtype=torch.long,
    )
    legal_lengths = torch.empty(len(positions), dtype=torch.long)
    for agent_id, position in enumerate(positions):
        _, action_ids, _ = get_neighbors(
            ~obstacles,
            tuple(map(int, position)),
            moves,
        )
        action_order[agent_id, : len(action_ids)] = torch.tensor(action_ids)
        legal_lengths[agent_id] = len(action_ids)
    return RankingBatch(
        action_order,
        legal_lengths,
        torch.ones(len(positions), dtype=torch.long),
    )


def _validate_collection_mode(planner, likelihood_mode):
    mode = validate_likelihood_mode(likelihood_mode)
    if planner.sampling != "probabilistic":
        raise ValueError("policy RL requires probabilistic sampling")
    _validated_positive_temperature(planner.sampling_temperature)
    if mode == "pibt_prefix" and planner._pibt_selector is None:
        raise ValueError("pibt_prefix requires PIBT collision shielding")
    return mode


def _categorical_generator(planner, sampling_seed):
    if planner._pibt_selector is not None:
        return None
    return torch.Generator(device="cpu").manual_seed(sampling_seed)


def _categorical_actions(planner, logits, observations, generator):
    if planner._pibt_selector is not None:
        return planner.select_actions(logits, observations)
    probabilities = _categorical_log_distribution(
        logits, planner.sampling_temperature,
    ).detach().exp().cpu()
    return torch.multinomial(probabilities, 1, generator=generator).squeeze(1).tolist()


@torch.no_grad()
def collect_policy_rollout(
    planner: NeuralPlanner,
    reference_model,
    grid_config: GridConfig,
    *,
    pibt_sampling_seed: int,
    max_episode_steps: int | None = None,
    tie_break_scale: float = 0.1,
    likelihood_mode: str = "pibt_prefix",
) -> PolicyRollout:
    """Collect frozen decisions; categorical PIBT likelihood is an approximate surrogate."""

    likelihood_mode = _validate_collection_mode(planner, likelihood_mode)
    effective_grid_config, limit = _grid_config_with_episode_limit(
        grid_config,
        max_episode_steps,
    )

    env = pogema_v0(grid_config=effective_grid_config)
    observations, _ = env.reset()
    planner.reset_states(env, pibt_sampling_seed=pibt_sampling_seed)
    generator = (
        _categorical_generator(planner, pibt_sampling_seed)
        if likelihood_mode == "categorical" else None
    )
    planner.model.eval()
    reference_model.eval()
    steps: list[PolicyRolloutStep] = []

    for _ in range(limit):
        if all(bool(value) for value in env.was_on_goal):
            break
        graph = planner.build_policy_graph(observations)
        logits = planner.model(graph)
        reference_logits = reference_model(graph)
        if likelihood_mode == "pibt_prefix":
            actions, trace = planner.select_actions_with_trace(logits, observations)
            ranking = ranking_batch_from_trace(trace, num_agents=len(observations))
            _validate_logits(reference_logits, ranking, "reference_logits")
            old_log_probs = plackett_luce_prefix_log_probs(
                logits,
                ranking,
                planner.sampling_temperature,
            )
            stored_actions = None
        else:
            ranking = None
            _validate_action_logits(reference_logits, "reference_logits")
            if reference_logits.shape != logits.shape:
                raise ValueError("reference_logits must match policy logits shape")
            actions = _categorical_actions(planner, logits, observations, generator)
            stored_actions = torch.tensor(actions, dtype=torch.long)
            old_log_probs = categorical_action_log_probs(
                logits, stored_actions, planner.sampling_temperature,
            )
        steps.append(
            PolicyRolloutStep(
                graph=graph.detach().cpu(),
                ranking=ranking,
                old_log_probs=old_log_probs.detach().cpu(),
                reference_logits=reference_logits.detach().cpu(),
                actions=stored_actions,
                likelihood_mode=likelihood_mode,
            )
        )

        observations, _, terminated, truncated, _ = env.step(actions)
        if all(terminated) or all(truncated):
            break

    success = all(bool(value) for value in env.was_on_goal)
    final_on_goal_fraction = sum(bool(value) for value in env.was_on_goal) / len(
        env.was_on_goal
    )
    num_steps = len(steps)
    score = terminal_team_score(
        success,
        num_steps,
        limit,
        final_on_goal_fraction,
        tie_break_scale,
    )
    return PolicyRollout(
        steps=tuple(steps),
        success=success,
        num_steps=num_steps,
        final_on_goal_fraction=final_on_goal_fraction,
        score=score,
        decision_count=sum(step.old_log_probs.numel() for step in steps),
    )


def collect_rollout_group(
    planner: NeuralPlanner,
    reference_model,
    grid_config: GridConfig,
    *,
    pibt_sampling_seeds: Sequence[int],
    max_episode_steps: int | None = None,
    tie_break_scale: float = 0.1,
    likelihood_mode: str = "pibt_prefix",
) -> PolicyRolloutGroup:
    """Collect same-instance rollouts and attach standardized team advantages."""

    likelihood_mode = _validate_collection_mode(planner, likelihood_mode)
    rollouts = tuple(
        collect_policy_rollout(
            planner,
            reference_model,
            grid_config,
            pibt_sampling_seed=sampling_seed,
            max_episode_steps=max_episode_steps,
            tie_break_scale=tie_break_scale,
            likelihood_mode=likelihood_mode,
        )
        for sampling_seed in pibt_sampling_seeds
    )
    advantages = group_relative_advantages(
        torch.tensor([rollout.score for rollout in rollouts], dtype=torch.float32)
    )
    return PolicyRolloutGroup(
        tuple(
            replace(rollout, advantage=float(advantage.item()))
            for rollout, advantage in zip(rollouts, advantages, strict=True)
        )
    )


def _validate_rollout_decisions(rollouts, likelihood_mode):
    for rollout in rollouts:
        for step in rollout.steps:
            if not isinstance(step, PolicyRolloutStep):
                raise ValueError("steps must contain PolicyRolloutStep values")
            if step.likelihood_mode != likelihood_mode:
                raise ValueError("rollout likelihood_mode does not match update likelihood_mode")
            num_agents = step.graph.num_nodes
            old = step.old_log_probs
            if (not isinstance(old, torch.Tensor) or old.shape != (num_agents,)
                    or not torch.is_floating_point(old) or not torch.isfinite(old).all()):
                raise ValueError("old_log_probs must be finite floating-point values of shape [N]")
            _validate_action_logits(step.reference_logits, "reference_logits")
            if step.reference_logits.shape[0] != num_agents:
                raise ValueError("reference_logits must match graph agent count")
            if likelihood_mode == "categorical":
                if step.ranking is not None:
                    raise ValueError("categorical steps must not carry a ranking")
                _validate_categorical_actions(step.actions, num_agents)
            else:
                if not isinstance(step.ranking, RankingBatch) or step.actions is not None:
                    raise ValueError("pibt_prefix steps require ranking and no categorical actions")
                if step.ranking.action_order.shape[0] != num_agents:
                    raise ValueError("ranking must match graph agent count")


def update_policy_from_rollouts(
    model,
    optimizer: torch.optim.Optimizer,
    rollouts: Sequence[PolicyRollout],
    *,
    device: str | torch.device,
    sampling_temperature: float,
    clip_epsilon: float,
    reference_kl_coef: float,
    entropy_coef: float,
    updates_per_epoch: int,
    minibatch_rollouts: int,
    graph_chunk_steps: int,
    max_grad_norm: float,
    shuffle_seed: int,
    likelihood_mode: str = "pibt_prefix",
) -> dict[str, float]:
    """Update a native policy with equal-weighted complete-rollout PPO losses."""

    likelihood_mode = validate_likelihood_mode(likelihood_mode)
    _validate_update_arguments(
        rollouts=rollouts,
        sampling_temperature=sampling_temperature,
        clip_epsilon=clip_epsilon,
        reference_kl_coef=reference_kl_coef,
        entropy_coef=entropy_coef,
        updates_per_epoch=updates_per_epoch,
        minibatch_rollouts=minibatch_rollouts,
        graph_chunk_steps=graph_chunk_steps,
        max_grad_norm=max_grad_norm,
        shuffle_seed=shuffle_seed,
    )
    _validate_rollout_decisions(rollouts, likelihood_mode)
    model.to(device)
    model.eval()
    metric_names = ("policy_loss", "reference_kl", "entropy", "clip_fraction")
    metric_sums = {name: 0.0 for name in metric_names}
    decision_rollouts = tuple(
        rollout for rollout in rollouts if rollout.decision_count > 0
    )
    if not decision_rollouts or all(
        rollout.advantage == 0.0 for rollout in decision_rollouts
    ):
        return {
            **metric_sums,
            "gradient_norm": 0.0,
            "optimizer_steps": 0.0,
        }

    generator = torch.Generator(device="cpu")
    generator.manual_seed(shuffle_seed)
    optimizer_steps = 0
    gradient_norm_sum = 0.0
    rollout_metric_count = 0

    for _ in range(updates_per_epoch):
        indices = torch.randperm(len(decision_rollouts), generator=generator).tolist()
        for start in range(0, len(indices), minibatch_rollouts):
            batch_indices = indices[start : start + minibatch_rollouts]
            optimizer.zero_grad(set_to_none=True)
            for rollout_index in batch_indices:
                rollout = decision_rollouts[rollout_index]
                decision_count = sum(
                    step.old_log_probs.numel() for step in rollout.steps
                )
                if decision_count != rollout.decision_count:
                    raise ValueError(
                        "rollout decision_count must match its stored decisions"
                    )
                rollout_metrics = {name: 0.0 for name in metric_names}
                for chunk_start in range(0, len(rollout.steps), graph_chunk_steps):
                    chunk = rollout.steps[
                        chunk_start : chunk_start + graph_chunk_steps
                    ]
                    graph_batch = Batch.from_data_list(
                        [step.graph for step in chunk]
                    ).to(device)
                    old_log_probs = torch.cat(
                        [step.old_log_probs for step in chunk]
                    ).to(device)
                    reference_logits = torch.cat(
                        [step.reference_logits for step in chunk]
                    ).to(device)
                    logits = model(graph_batch)
                    if likelihood_mode == "pibt_prefix":
                        ranking = _concatenate_rankings(
                            [step.ranking for step in chunk], device=torch.device(device)
                        )
                        new_log_probs = plackett_luce_prefix_log_probs(
                            logits,
                            ranking,
                            sampling_temperature,
                        )
                        reference_kl, entropy = legal_policy_stats(
                            logits,
                            reference_logits,
                            ranking,
                            sampling_temperature,
                        )
                    else:
                        actions = torch.cat([step.actions for step in chunk]).to(device)
                        new_log_probs = categorical_action_log_probs(
                            logits, actions, sampling_temperature,
                        )
                        reference_kl, entropy = categorical_policy_stats(
                            logits, reference_logits, sampling_temperature,
                        )
                    ratio = torch.exp(new_log_probs - old_log_probs)
                    advantage = torch.as_tensor(
                        rollout.advantage,
                        dtype=ratio.dtype,
                        device=ratio.device,
                    )
                    unclipped = ratio * advantage
                    clipped = ratio.clamp(
                        1.0 - clip_epsilon, 1.0 + clip_epsilon
                    ) * advantage
                    policy_loss = -torch.minimum(unclipped, clipped)
                    clip_fraction = (
                        (ratio - 1.0).abs() > clip_epsilon
                    ).to(torch.float32)
                    _require_finite(
                        ("logits", logits),
                        ("old_log_probs", old_log_probs),
                        ("new_log_probs", new_log_probs),
                        ("ratio", ratio),
                        ("policy_loss", policy_loss),
                        ("reference_kl", reference_kl),
                        ("entropy", entropy),
                    )
                    objective = (
                        policy_loss
                        + reference_kl_coef * reference_kl
                        - entropy_coef * entropy
                    )
                    _require_finite(("objective", objective))
                    weight = 1.0 / len(batch_indices) / decision_count
                    (objective.sum() * weight).backward()

                    values = {
                        "policy_loss": policy_loss,
                        "reference_kl": reference_kl,
                        "entropy": entropy,
                        "clip_fraction": clip_fraction,
                    }
                    for name, value in values.items():
                        rollout_metrics[name] += float(value.detach().sum().item())

                for name in metric_names:
                    metric_sums[name] += rollout_metrics[name] / decision_count
                rollout_metric_count += 1

            gradients = tuple(
                parameter.grad
                for parameter in model.parameters()
                if parameter.grad is not None
            )
            _require_finite(
                *(("gradient", gradient) for gradient in gradients)
            )
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_grad_norm
            )
            _require_finite(("gradient_norm", gradient_norm))
            optimizer.step()
            _require_finite(
                *(("parameter", parameter) for parameter in model.parameters())
            )
            optimizer_steps += 1
            gradient_norm_sum += float(gradient_norm.detach().item())

    return {
        **{
            name: value / rollout_metric_count
            for name, value in metric_sums.items()
        },
        "gradient_norm": gradient_norm_sum / optimizer_steps,
        "optimizer_steps": float(optimizer_steps),
    }


@torch.no_grad()
def validate_policy(
    planner: NeuralPlanner,
    reference_model,
    grid_configs: Sequence[GridConfig],
    *,
    pibt_sampling_seeds: Sequence[int],
    max_episode_steps: int | None = None,
    tie_break_scale: float = 0.1,
    likelihood_mode: str = "pibt_prefix",
) -> dict[str, float]:
    """Evaluate the ordinary action path on fixed instance and sampling seeds."""

    likelihood_mode = _validate_collection_mode(planner, likelihood_mode)
    if not grid_configs or len(grid_configs) != len(pibt_sampling_seeds):
        raise ValueError(
            "grid_configs and pibt_sampling_seeds must have equal non-zero length"
        )
    planner.model.eval()
    reference_model.eval()
    successes = 0
    success_steps: list[int] = []
    final_on_goal_fractions: list[float] = []
    scores: list[float] = []
    limits: list[int] = []
    reference_kl_sum = 0.0
    reference_kl_count = 0

    for grid_config, sampling_seed in zip(
        grid_configs, pibt_sampling_seeds, strict=True
    ):
        effective_grid_config, limit = _grid_config_with_episode_limit(
            grid_config,
            max_episode_steps,
        )
        limits.append(limit)
        env = pogema_v0(grid_config=effective_grid_config)
        observations, _ = env.reset()
        planner.reset_states(env, pibt_sampling_seed=sampling_seed)
        generator = (
            _categorical_generator(planner, sampling_seed)
            if likelihood_mode == "categorical" else None
        )

        steps = 0
        for _ in range(limit):
            graph = planner.build_policy_graph(observations)
            logits = planner.model(graph)
            reference_logits = reference_model(graph)
            if likelihood_mode == "pibt_prefix":
                legal_ranking = _legal_ranking_from_observations(
                    observations,
                    effective_grid_config.MOVES,
                )
                reference_kl, _ = legal_policy_stats(
                    logits,
                    reference_logits,
                    legal_ranking,
                    planner.sampling_temperature,
                )
                actions = planner.select_actions(logits, observations)
            else:
                reference_kl, _ = categorical_policy_stats(
                    logits, reference_logits, planner.sampling_temperature,
                )
                actions = _categorical_actions(planner, logits, observations, generator)
            _require_finite(("reference_kl", reference_kl))
            reference_kl_sum += float(reference_kl.sum().item())
            reference_kl_count += reference_kl.numel()
            observations, _, terminated, truncated, _ = env.step(actions)
            steps += 1
            if all(terminated) or all(truncated):
                break

        success = all(bool(value) for value in env.was_on_goal)
        final_on_goal_fraction = sum(
            bool(value) for value in env.was_on_goal
        ) / len(env.was_on_goal)
        if success:
            successes += 1
            success_steps.append(steps)
        final_on_goal_fractions.append(final_on_goal_fraction)
        scores.append(
            terminal_team_score(
                success,
                steps,
                limit,
                final_on_goal_fraction,
                tie_break_scale,
            )
        )

    episode_count = len(grid_configs)
    return {
        "success_rate": successes / episode_count,
        "mean_success_steps": (
            sum(success_steps) / len(success_steps)
            if success_steps
            else sum(limits) / len(limits)
        ),
        "mean_final_on_goal_fraction": sum(final_on_goal_fractions)
        / episode_count,
        "mean_score": sum(scores) / episode_count,
        "mean_reference_kl": reference_kl_sum / reference_kl_count,
    }


def _concatenate_rankings(
    rankings: Sequence[RankingBatch], device: torch.device
) -> RankingBatch:
    return RankingBatch(
        *(torch.cat([getattr(ranking, name) for ranking in rankings]).to(device)
          for name in ("action_order", "legal_lengths", "prefix_lengths"))
    )


def _require_finite(*named_tensors: tuple[str, torch.Tensor]) -> None:
    for name, tensor in named_tensors:
        if not torch.isfinite(tensor).all():
            raise FloatingPointError(f"{name} must contain only finite values")


def _validate_update_arguments(
    *,
    rollouts: Sequence[PolicyRollout],
    sampling_temperature: float,
    clip_epsilon: float,
    reference_kl_coef: float,
    entropy_coef: float,
    updates_per_epoch: int,
    minibatch_rollouts: int,
    graph_chunk_steps: int,
    max_grad_norm: float,
    shuffle_seed: int,
) -> None:
    if not rollouts:
        raise ValueError("rollouts must not be empty")
    _validated_positive_temperature(sampling_temperature)
    for name, value in (
        ("clip_epsilon", clip_epsilon),
        ("max_grad_norm", max_grad_norm),
    ):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    for name, value in (
        ("reference_kl_coef", reference_kl_coef),
        ("entropy_coef", entropy_coef),
    ):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{name} must be finite and non-negative")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")
    for name, value in (
        ("updates_per_epoch", updates_per_epoch),
        ("minibatch_rollouts", minibatch_rollouts),
        ("graph_chunk_steps", graph_chunk_steps),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if isinstance(shuffle_seed, bool) or not isinstance(shuffle_seed, int):
        raise ValueError("shuffle_seed must be an integer")
    for rollout in rollouts:
        if not isinstance(rollout, PolicyRollout):
            raise ValueError("rollouts must contain PolicyRollout values")
        if not math.isfinite(rollout.advantage):
            raise ValueError("rollout advantages must be finite")
        if not rollout.steps:
            if (
                not rollout.success
                or rollout.num_steps != 0
                or rollout.decision_count != 0
            ):
                raise ValueError("empty rollouts must be successful zero-step rollouts")
        elif rollout.decision_count <= 0:
            raise ValueError("rollout decision_count must be positive")


def _validate_logits(logits: torch.Tensor, ranking: RankingBatch, name: str) -> None:
    if not isinstance(logits, torch.Tensor) or logits.ndim != 2:
        raise ValueError(f"{name} must have shape [N, 5]")
    if logits.shape != (ranking.action_order.shape[0], _NUM_ACTIONS):
        raise ValueError(f"{name} must have shape [N, 5]")
    if not torch.is_floating_point(logits) or not torch.isfinite(logits).all():
        raise ValueError(f"{name} must be finite floating-point values")


def _validated_positive_temperature(sampling_temperature: float) -> float:
    if (
        isinstance(sampling_temperature, bool)
        or not isinstance(sampling_temperature, Real)
        or not math.isfinite(sampling_temperature)
        or sampling_temperature <= 0
    ):
        raise ValueError("sampling_temperature must be finite and positive")
    return float(sampling_temperature)


def _ranking_tensors_on(
    ranking: RankingBatch, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        ranking.action_order.to(device),
        ranking.legal_lengths.to(device),
        ranking.prefix_lengths.to(device),
    )


def _legal_action_mask(
    action_order: torch.Tensor, legal_lengths: torch.Tensor, logits: torch.Tensor
) -> torch.Tensor:
    positions = torch.arange(_NUM_ACTIONS, device=logits.device)
    legal_positions = positions.unsqueeze(0) < legal_lengths.unsqueeze(1)
    legal_counts = torch.zeros_like(logits, dtype=torch.long)
    legal_counts.scatter_add_(
        1,
        action_order.clamp_min(0),
        legal_positions.to(dtype=torch.long),
    )
    return legal_counts.bool()


def _validate_unit_interval(value: float, name: str, *, closed: bool) -> None:
    upper = "[0, 1]" if closed else "[0, 1)"
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be finite and in {upper}")
    upper_ok = value <= 1.0 if closed else value < 1.0
    if not math.isfinite(value) or value < 0.0 or not upper_ok:
        raise ValueError(f"{name} must be finite and in {upper}")
