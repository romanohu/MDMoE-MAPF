"""HMAGAT's RL-trained per-agent softmax temperature head.

Adapted from ``proroklab/hmagat`` at commit
``f664ae816c7f926606c2b22eef2cb8d92878acf3`` (MIT), file
``hmagat/modules/temperature_sampling/actor_critic.py`` (``SimpleLocalActor``
and ``CombinedModel``).

The released ``checkpoints/hmagat_temperature_module/epoch_43.pt`` corresponds
to ``--temperature_actor_critic simple-local-val-init --temperature_embedding_size 32``
and is evaluated with ``--temperature_min_val 0.5 --temperature_max_val 0.9``.
Only the actor is needed at evaluation time.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

HMAGAT_TEMPERATURE_EMBEDDING = 32
_NUM_ACTIONS = 5


class HMAGATTemperatureActor(nn.Module):
    """Predict one softmax temperature per agent from local observability."""

    def __init__(
        self,
        *,
        embedding_size: int = HMAGAT_TEMPERATURE_EMBEDDING,
        min_value: float = 0.5,
        max_value: float = 0.9,
    ) -> None:
        super().__init__()
        if not math.isfinite(min_value) or min_value <= 0.0:
            raise ValueError("min_value must be finite and positive")
        if not math.isfinite(max_value) or max_value <= min_value:
            raise ValueError("max_value must be finite and greater than min_value")

        self.min_value = float(min_value)
        self.max_value = float(max_value)
        # Upstream clamps instead of rescaling only for a near-[0, 1] range;
        # the released configuration (0.5, 0.9) takes the rescaling branch.
        self.clamp_output = min_value < 0.1 and max_value > 0.9
        self.scale_value = not self.clamp_output

        self.logit_lin = nn.Linear(_NUM_ACTIONS, embedding_size, bias=False)
        self.target_vec_lin = nn.Linear(3, embedding_size, bias=False)
        self.num_neighbours_lin = nn.Linear(1, embedding_size, bias=False)
        self.num_obstacles_lin = nn.Linear(1, embedding_size, bias=False)
        self.process_lin = nn.Linear(embedding_size, 1)

    def forward(
        self,
        logits: torch.Tensor,
        node_features: torch.Tensor,
        target_vec: torch.Tensor,
    ) -> torch.Tensor:
        # Upstream indexes the *width* axis of the [N, C, H, W] observation and
        # normalises by (C - 2) * (H - 2), which is 22 for the 13x13 padded FOV.
        # This is reproduced verbatim: the released actor was trained with it.
        num_cells = (node_features.shape[1] - 2) * (node_features.shape[2] - 2)
        num_neighbours = node_features[:, :, :, 1].sum(dim=(1, 2)) / num_cells
        num_obstacles = node_features[:, :, :, 0].sum(dim=(1, 2)) / num_cells

        target_vec = target_vec[:, :2]
        target_vec = torch.cat(
            (target_vec, target_vec.abs().sum(dim=-1, keepdim=True)),
            dim=-1,
        )

        hidden = self.logit_lin(logits)
        hidden = hidden + self.target_vec_lin(target_vec)
        hidden = hidden + self.num_neighbours_lin(num_neighbours.unsqueeze(-1))
        hidden = hidden + self.num_obstacles_lin(num_obstacles.unsqueeze(-1))
        temperature = torch.sigmoid(self.process_lin(F.relu(hidden)))

        if self.clamp_output:
            temperature = temperature.clamp(self.min_value, self.max_value)
        if self.scale_value:
            temperature = (
                self.max_value - self.min_value
            ) * temperature + self.min_value
        return temperature


class TemperatureScaledHMAGAT(nn.Module):
    """Divide HMAGAT's action logits by the actor's per-agent temperature."""

    def __init__(self, network: nn.Module, actor: nn.Module) -> None:
        super().__init__()
        self.network = network
        self.actor = actor

    def forward(self, node_features: torch.Tensor, hypergraph) -> torch.Tensor:
        logits = self.network(node_features, hypergraph)
        temperature = self.actor(logits, node_features, hypergraph["target_vec"])
        return logits / temperature
