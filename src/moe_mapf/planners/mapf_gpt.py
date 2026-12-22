"""Self-contained MAPF-GPT inference adapter.

This bundles the GPT model, the tokenizer and shared compiled shortest-path
computation so that a MAPF-GPT checkpoint can be loaded and evaluated
through the same :class:`~moe_mapf.inference.Planner` protocol as the neural GNN
policies -- ``reset_states(env)`` + ``act(observations) -> list[int]``.

MAPF-GPT checkpoints are loaded from local files. Pogema's soft collision
system remains the default, and the shared Python PIBT selector can optionally
shield the five action logits.

Reference: Andreychuk et al., "MAPF-GPT: Imitation Learning for Multi-Agent
Pathfinding at Scale" (AAAI 2025).

Official MAPF-GPT implementation:
https://github.com/CognitiveAISystems/MAPF-GPT

LaGAT's MAPF-GPT integration, used as the source for this adapter:
https://github.com/proroklab/lagat/tree/main/gpt
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit
import torch
import torch.nn as nn
import torch.nn.functional as F

from moe_mapf.features import get_cost_to_go_matrix
from moe_mapf.planners.pibt import build_pibt_action_selector

# --------------------------------------------------------------------------- #
# Exact cost-to-go and nearest-agent searches.
# --------------------------------------------------------------------------- #
_MOVES4 = ((-1, 0), (1, 0), (0, -1), (0, 1))


def bfs_cost(grid: np.ndarray, si: int, sj: int) -> np.ndarray:
    """Shortest-path distance from ``(si, sj)`` over free cells; -1 if unreachable."""
    distances = get_cost_to_go_matrix(grid, (si, sj))
    result = np.full(distances.shape, -1, dtype=np.int64)
    np.copyto(result, distances, where=np.isfinite(distances), casting="unsafe")
    return result


@njit(cache=True)
def _nearest_agent_ids(obstacles, positions, count):
    height, width = obstacles.shape
    n = len(positions)
    limit = min(n, count)
    result = np.full((n, count), -1, dtype=np.int64)
    heads = np.full((height, width), -1, dtype=np.int64)
    following = np.empty(n, dtype=np.int64)
    for i in range(n):
        row, col = positions[i]
        following[i] = heads[row, col]
        heads[row, col] = i
    # Reuse storage across roots; stamps avoid clearing an entire grid per agent.
    visited = np.zeros((height, width), dtype=np.int64)
    queue = np.empty(height * width, dtype=np.int64)
    candidates = np.empty(n, dtype=np.int64)
    for i in range(n):
        row, col = positions[i]
        stamp = i + 1
        visited[row, col] = stamp
        queue[0] = row * width + col
        start, end, filled = 0, 1, 0
        while start < end and filled < limit:
            found = 0
            for cursor in range(start, end):
                cell = queue[cursor]
                row, col = cell // width, cell % width
                agent = heads[row, col]
                while agent >= 0:
                    candidates[found] = agent
                    found += 1
                    agent = following[agent]
            # Finish this full distance layer before truncating, preserving ID ties.
            ordered = np.sort(candidates[:found])
            take = min(limit - filled, found)
            result[i, filled:filled + take] = ordered[:take]
            filled += take
            if filled >= limit:
                break
            next_end = end
            for cursor in range(start, end):
                cell = queue[cursor]
                row, col = cell // width, cell % width
                for dr, dc in _MOVES4:
                    nr, nc = row + dr, col + dc
                    if (0 <= nr < height and 0 <= nc < width
                            and not obstacles[nr, nc] and visited[nr, nc] != stamp):
                        visited[nr, nc] = stamp
                        queue[next_end] = nr * width + nc
                        next_end += 1
            start, end = end, next_end
    return result


def nearest_agent_ids(grid, positions, count):
    obstacles = np.asarray(grid)
    positions = np.asarray(positions)
    if obstacles.ndim != 2 or positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError("Expected a 2D grid and [N, 2] positions")
    if (not np.issubdtype(positions.dtype, np.integer)
            or np.any(positions < 0)
            or np.any(positions >= np.array(obstacles.shape))):
        raise ValueError("Positions must be integer coordinates within the grid")
    if not isinstance(count, (int, np.integer)) or count < 0:
        raise ValueError("count must be a non-negative integer")
    return _nearest_agent_ids(obstacles != 0, positions.astype(np.int64, copy=False), count)


def generate_cost2go_obs(
    cost2go: np.ndarray, pos, offset: int, limit: int
) -> np.ndarray:
    """Local cost-to-go window centred on ``pos`` (matches the reference C++)."""
    x, y = pos[0] - offset, pos[1] - offset
    window = cost2go[x : x + 2 * offset + 1, y : y + 2 * offset + 1].astype(np.int64)
    reachable = window >= 0
    middle = window[offset, offset]
    v = window - middle
    v = np.where(v > limit, limit * 2, v)
    v = np.where(v < -limit, -limit * 2, v)
    return np.where(reachable, v, -limit * 4)


# --------------------------------------------------------------------------- #
# tokenizer (from gpt/tokenizer/tokenizer.py + parameters.py)
# --------------------------------------------------------------------------- #
@dataclass
class InputParameters:
    num_agents: int = 13
    num_previous_actions: int = 5
    agents_radius: int = 5
    cost2go_value_limit: int = 20
    cost2go_radius: int = 5
    context_size: int = 256


class Encoder:
    def __init__(self, cfg: InputParameters):
        self.cfg = cfg
        lim = cfg.cost2go_value_limit
        self.coord_range = list(range(-lim, lim + 1)) + [-lim * 4, -lim * 2, lim * 2]
        self.actions_range = ["n", "w", "u", "d", "l", "r"]
        self.next_action_range = [format(i, "04b") for i in range(16)]
        tokens = self.coord_range + self.actions_range + self.next_action_range + ["!"]
        self.vocab = {tok: idx for idx, tok in enumerate(tokens)}

    def encode(self, observation) -> list[int]:
        lim = self.cfg.cost2go_value_limit

        def clamp(v):
            return max(-lim, min(lim, v))

        agents_indices: list[int] = []
        for agent in observation["agents"]:
            agents_indices += [
                self.vocab[clamp(agent["relative_pos"][0])],
                self.vocab[clamp(agent["relative_pos"][1])],
                self.vocab[clamp(agent["relative_goal"][0])],
                self.vocab[clamp(agent["relative_goal"][1])],
            ]
            agents_indices += [self.vocab[a] for a in agent["previous_actions"]]
            agents_indices.append(self.vocab[agent["next_action"]])
        pad = (self.cfg.num_agents - len(observation["agents"])) * (
            5 + self.cfg.num_previous_actions
        )
        agents_indices += [self.vocab["!"]] * max(0, pad)

        cost2go_indices = [
            self.vocab[v] for v in np.asarray(observation["cost2go"]).flatten()
        ]
        tail = self.cfg.context_size - len(cost2go_indices) - len(agents_indices)
        return cost2go_indices + agents_indices + [self.vocab["!"]] * tail


# --------------------------------------------------------------------------- #
# GPT model (from gpt/model.py, PIBT paths removed)
# --------------------------------------------------------------------------- #
@dataclass
class GPTConfig:
    block_size: int = 256
    vocab_size: int = 67
    n_layer: int = 8
    n_head: int = 8
    n_embd: int = 256
    dropout: float = 0.0
    bias: bool = False


class _LayerNorm(nn.Module):
    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class _Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.n_head, self.n_embd, self.dropout = cfg.n_head, cfg.n_embd, cfg.dropout

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=False)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class _MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))


class _Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln_1 = _LayerNorm(cfg.n_embd, cfg.bias)
        self.attn = _Attention(cfg)
        self.ln_2 = _LayerNorm(cfg.n_embd, cfg.bias)
        self.mlp = _MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([_Block(config) for _ in range(config.n_layer)]),
                ln_f=_LayerNorm(config.n_embd, config.bias),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight

    def forward(self, idx):
        b, t = idx.size()
        pos = torch.arange(0, t, dtype=torch.long, device=idx.device)
        x = self.transformer.drop(self.transformer.wte(idx) + self.transformer.wpe(pos))
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        return self.lm_head(x[:, [-1], :])

    @torch.no_grad()
    def action_logits(self, idx):
        return self(idx)[:, -1, :5]

    @torch.no_grad()
    def act(self, idx, do_sample=True, sampling_temperature=1.0):
        logits = self(idx)[:, -1, :]
        mask = torch.full_like(logits, float("-inf"))
        mask[:, :5] = logits[:, :5]
        probs = F.softmax(mask / sampling_temperature, dim=-1)
        if do_sample:
            nxt = torch.multinomial(probs, num_samples=1)
        else:
            nxt = torch.topk(probs, k=1, dim=-1).indices
        return nxt.squeeze(-1)


def _strip_prefix(state_dict, prefix="_orig_mod."):
    return {
        (k[len(prefix) :] if k.startswith(prefix) else k): v
        for k, v in state_dict.items()
    }


# --------------------------------------------------------------------------- #
# planner (adapted from gpt/inference.py::MAPFGPTInference)
# --------------------------------------------------------------------------- #
_MOVE_TO_LETTER = {(0, 0): "w", (-1, 0): "u", (1, 0): "d", (0, -1): "l", (0, 1): "r"}


class MAPFGPTPlanner:
    """MAPF-GPT policy exposing the unified ``reset_states`` / ``act`` protocol."""

    def __init__(
        self,
        fpath: str = "model-6M.pt",
        device: str = "cpu",
        num_agents: int = 13,
        num_previous_actions: int = 5,
        cost2go_value_limit: int = 20,
        agents_radius: int = 5,
        cost2go_radius: int = 5,
        context_size: int = 256,
        do_sample: bool = True,
        sampling_temperature: float = 1.0,
        collision_shielding: str = "naive",
        seed: int = 0,
        batch_size: int | None = None,
        **_,
    ) -> None:
        if batch_size is not None and (
            isinstance(batch_size, (bool, np.bool_))
            or not isinstance(batch_size, (int, np.integer))
            or batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer or None")
        self.batch_size = batch_size
        self.device = device
        self.do_sample = do_sample
        self.sampling_temperature = sampling_temperature
        self.num_agents = num_agents
        self.num_previous_actions = num_previous_actions
        self.cost2go_radius = cost2go_radius
        self.cost2go_value_limit = cost2go_value_limit
        self.agents_radius = agents_radius
        self.encoder = Encoder(
            InputParameters(
                num_agents=num_agents,
                num_previous_actions=num_previous_actions,
                agents_radius=agents_radius,
                cost2go_value_limit=cost2go_value_limit,
                cost2go_radius=cost2go_radius,
                context_size=context_size,
            )
        )
        self.net = self._load_net(fpath, device)
        self._cost2go: dict[tuple[int, int], np.ndarray] = {}
        self._cost2go_obstacles = None
        self.actions_history = None
        self.position_history = None
        self._pibt_selector = build_pibt_action_selector(
            collision_shielding=collision_shielding,
            sampling="probabilistic" if do_sample else "deterministic",
            sampling_temperature=sampling_temperature,
            seed=seed,
        )

    def _load_net(self, fpath, device) -> GPT:
        path = Path(fpath)
        checkpoint = torch.load(path, map_location=device)
        net = GPT(GPTConfig(**checkpoint["model_args"]))
        net.load_state_dict(_strip_prefix(checkpoint["model"]), strict=False)
        return net.to(device).eval()

    def reset_states(self, env=None) -> None:
        self._cost2go = {}
        self._cost2go_obstacles = None
        self.actions_history = None
        self.position_history = None
        if self._pibt_selector is not None:
            self._pibt_selector.reset(env)

    def _cost2go_from(self, grid: np.ndarray, pos) -> np.ndarray:
        pos = (int(pos[0]), int(pos[1]))
        if pos not in self._cost2go:
            self._cost2go[pos] = bfs_cost(grid, pos[0], pos[1])
        return self._cost2go[pos]

    def cached_distances(self, observations):
        if self._cost2go_obstacles is None or not observations:
            return None
        try:
            if not np.array_equal(observations[0]["global_obstacles"], self._cost2go_obstacles):
                return None
            distances = np.asarray([
                self._cost2go[tuple(obs["global_target_xy"])][tuple(obs["global_xy"])]
                for obs in observations
            ], dtype=np.float64)
            return np.where(distances < 0, np.inf, distances)
        except (KeyError, IndexError, TypeError, ValueError):
            return None

    def _generate_inputs(self, observations, grid):
        next_actions = []
        for obs in observations:
            c2g = self._cost2go_from(grid, obs["global_target_xy"])
            cur = c2g[obs["global_xy"][0], obs["global_xy"][1]]
            bits = ""
            for dx, dy in _MOVES4:
                nx, ny = obs["global_xy"][0] + dx, obs["global_xy"][1] + dy
                nv = c2g[nx, ny]
                bits += "1" if (nv >= 0 and cur > nv) else "0"
            next_actions.append(bits)

        global_xy = [obs["global_xy"] for obs in observations]
        nearest = nearest_agent_ids(grid, np.asarray(global_xy), self.num_agents)
        inputs = []
        for idx, obs in enumerate(observations):
            agents_info = []
            for n in nearest[idx]:
                if n < 0:
                    break
                rel_xy = (
                    observations[n]["global_xy"][0] - obs["global_xy"][0],
                    observations[n]["global_xy"][1] - obs["global_xy"][1],
                )
                if (
                    abs(rel_xy[0]) <= self.agents_radius
                    and abs(rel_xy[1]) <= self.agents_radius
                ):
                    agents_info.append(
                        {
                            "relative_pos": rel_xy,
                            "relative_goal": (
                                observations[n]["global_target_xy"][0]
                                - obs["global_xy"][0],
                                observations[n]["global_target_xy"][1]
                                - obs["global_xy"][1],
                            ),
                            "previous_actions": self.actions_history[n],
                            "next_action": next_actions[n],
                        }
                    )
            goal_c2g = self._cost2go_from(grid, obs["global_target_xy"])
            inputs.append(
                {
                    "agents": agents_info,
                    "cost2go": generate_cost2go_obs(
                        goal_c2g,
                        obs["global_xy"],
                        self.cost2go_radius,
                        self.cost2go_value_limit,
                    ),
                }
            )
        return inputs

    @torch.no_grad()
    def act(self, observations) -> list[int]:
        n = len(observations)
        grid = np.asarray(observations[0]["global_obstacles"]).astype(np.int64)
        if self._cost2go_obstacles is None:
            self._cost2go_obstacles = grid.copy()
        if self.actions_history is None:
            self.actions_history = [["n"] * self.num_previous_actions for _ in range(n)]
            self.position_history = [[tuple(obs["global_xy"])] for obs in observations]
        else:
            for i in range(n):
                self.position_history[i].append(tuple(observations[i]["global_xy"]))
                move = (
                    self.position_history[i][-1][0] - self.position_history[i][-2][0],
                    self.position_history[i][-1][1] - self.position_history[i][-2][1],
                )
                self.actions_history[i].append(_MOVE_TO_LETTER.get(move, "w"))
                self.actions_history[i] = self.actions_history[i][
                    -self.num_previous_actions :
                ]

        inputs = self._generate_inputs(observations, grid)
        tokens = torch.tensor(
            [self.encoder.encode(inp) for inp in inputs],
            dtype=torch.long,
            device=self.device,
        )
        if self._pibt_selector is not None:
            if self.batch_size is not None and n > self.batch_size:
                logits = torch.cat([
                    self.net.action_logits(tokens[start : start + self.batch_size])
                    for start in range(0, n, self.batch_size)
                ])
            else:
                logits = self.net.action_logits(tokens)
            distances = (self.cached_distances(observations)
                         if self._pibt_selector.instance is None else None)
            return self._pibt_selector.select(logits, observations, initial_distances=distances)
        if self.batch_size is not None and n > self.batch_size:
            logits = torch.cat([
                self.net(tokens[start : start + self.batch_size])[:, -1, :]
                for start in range(0, n, self.batch_size)
            ])
            mask = torch.full_like(logits, float("-inf"))
            mask[:, :5] = logits[:, :5]
            probs = F.softmax(mask / self.sampling_temperature, dim=-1)
            # Sample once for all agents, preserving the original RNG draw shape.
            if self.do_sample:
                actions = torch.multinomial(probs, num_samples=1)
            else:
                actions = torch.topk(probs, k=1, dim=-1).indices
            return actions.squeeze(-1).cpu().numpy().tolist()
        actions = self.net.act(
            tokens,
            do_sample=self.do_sample,
            sampling_temperature=self.sampling_temperature,
        )
        return actions.reshape(-1).cpu().numpy().tolist()
