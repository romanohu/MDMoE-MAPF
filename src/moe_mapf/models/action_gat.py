"""Compact action-token policy components for MAPF."""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral, Real

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv

from ..features import DEFAULT_CHANNELS, normalise_channels
from .base import SaveReconstructMixin


POGEMA_ACTION_DELTAS: tuple[tuple[int, int], ...] = (
    (0, 0),
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
)


def _positive_integer(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _make_activation(name: str) -> nn.Module:
    if not isinstance(name, str) or name not in {"silu", "relu"}:
        raise ValueError("activation must be 'silu' or 'relu'")
    return nn.SiLU() if name == "silu" else nn.ReLU()


class DepthwiseResidualBlock(nn.Module):
    """One compact full-resolution spatial residual block."""

    def __init__(
        self,
        channels: int,
        dilation: int,
        groups: int,
        *,
        activation: str = "silu",
    ) -> None:
        super().__init__()
        self.residual = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                groups=channels,
                bias=False,
            ),
            nn.GroupNorm(groups, channels),
            _make_activation(activation),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(groups, channels),
        )
        self.activation = _make_activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.residual(x))


class CompactSpatialEncoder(nn.Module):
    """Preserve the FOV grid while covering it with dilated convolutions."""

    def __init__(
        self,
        *,
        in_channels: int,
        channels: int,
        dilations: tuple[int, ...],
        groups: int,
        activation: str = "silu",
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
            _make_activation(activation),
        )
        self.blocks = nn.Sequential(
            *[
                DepthwiseResidualBlock(
                    channels, dilation, groups, activation=activation
                )
                for dilation in dilations
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.stem(x))


class ActionTokenizer(nn.Module):
    """Build one token for each Pogema action from an encoded feature grid."""

    def __init__(
        self,
        *,
        spatial_channels: int,
        token_dim: int,
        action_embedding_dim: int,
        obs_radius: int,
        cost_channel_index: int,
        activation: str = "silu",
    ) -> None:
        super().__init__()
        self.obs_radius = int(obs_radius)
        self.cost_channel_index = int(cost_channel_index)
        deltas = torch.tensor(POGEMA_ACTION_DELTAS, dtype=torch.long)
        self.register_buffer("destination_rows", deltas[:, 0] + self.obs_radius)
        self.register_buffer("destination_cols", deltas[:, 1] + self.obs_radius)
        self.action_embedding = nn.Embedding(
            len(POGEMA_ACTION_DELTAS),
            action_embedding_dim,
        )
        input_dim = 2 * spatial_channels + 1 + action_embedding_dim
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, token_dim),
            _make_activation(activation),
            nn.Linear(token_dim, token_dim),
            nn.LayerNorm(token_dim),
        )

    def forward(
        self,
        spatial_features: torch.Tensor,
        observations: torch.Tensor,
    ) -> torch.Tensor:
        center = spatial_features[:, :, self.obs_radius, self.obs_radius]
        destination = spatial_features[
            :, :, self.destination_rows, self.destination_cols
        ].transpose(1, 2)

        cost = observations[:, self.cost_channel_index]
        center_cost = cost[:, self.obs_radius, self.obs_radius][:, None]
        destination_cost = cost[:, self.destination_rows, self.destination_cols]
        cost_delta = destination_cost - center_cost

        num_agents = spatial_features.size(0)
        action_count = len(POGEMA_ACTION_DELTAS)
        center = center[:, None, :].expand(-1, action_count, -1)
        action_embedding = self.action_embedding.weight[None].expand(num_agents, -1, -1)
        action_inputs = torch.cat(
            (center, destination, cost_delta[:, :, None], action_embedding),
            dim=-1,
        )
        return self.mlp(action_inputs)


def expand_action_graph(
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    num_agents: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand an agent graph into sparse intra-agent and same-action edges."""

    action_count = len(POGEMA_ACTION_DELTAS)
    agent_ids = torch.arange(
        num_agents,
        out=edge_index.new_empty((num_agents,)),
    )
    actions = torch.arange(
        action_count,
        out=edge_index.new_empty((action_count,)),
    )
    intra_sources = actions.repeat_interleave(action_count - 1)
    target_candidates = actions[:-1][None].expand(action_count, -1)
    intra_targets = (
        target_candidates
        + (
            target_candidates >= actions[:, None]
        )
    ).reshape(-1)
    intra_index = torch.stack(
        (
            (agent_ids[:, None] * action_count + intra_sources).reshape(-1),
            (agent_ids[:, None] * action_count + intra_targets).reshape(-1),
        ),
        dim=0,
    )
    intra_attr = edge_attr.new_zeros(
        intra_index.size(1),
        edge_attr.size(1),
    )

    communication_index = torch.stack(
        (
            (edge_index[0, :, None] * action_count + actions).reshape(-1),
            (edge_index[1, :, None] * action_count + actions).reshape(-1),
        ),
        dim=0,
    )
    communication_attr = edge_attr[:, None, :].expand(-1, action_count, -1)
    communication_attr = communication_attr.reshape(-1, edge_attr.size(1))

    return (
        torch.cat((intra_index, communication_index), dim=1),
        torch.cat((intra_attr, communication_attr), dim=0),
    )


class RecurrentActionProcessor(nn.Module):
    """Apply one edge-aware GAT/GRU processor for multiple shared rounds."""

    def __init__(
        self,
        *,
        token_dim: int,
        heads: int,
        edge_dim: int,
        rounds: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.rounds = rounds
        self.input_norm = nn.LayerNorm(token_dim)
        self.attention = GATv2Conv(
            token_dim,
            token_dim // heads,
            heads=heads,
            concat=True,
            edge_dim=edge_dim,
            add_self_loops=False,
            dropout=dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRUCell(token_dim, token_dim)
        self.output_norm = nn.LayerNorm(token_dim)

    def forward(
        self,
        tokens: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        action_count = tokens.size(1)
        token_dim = tokens.size(2)
        hidden = tokens.reshape(-1, token_dim)
        for _ in range(self.rounds):
            messages = self.attention(
                self.input_norm(hidden),
                edge_index=edge_index,
                edge_attr=edge_attr,
            )
            hidden = self.output_norm(self.gru(self.dropout(messages), hidden))
        return hidden.reshape(-1, action_count, token_dim)


@dataclass(eq=False, repr=False)
class ReCATPlanner(SaveReconstructMixin, nn.Module):
    """Compact five-token MAPF policy with recurrent shared communication."""

    obs_radius: int = 5
    feature_channels: tuple[str, ...] = DEFAULT_CHANNELS
    edge_dim: int = 3
    num_classes: int = 5
    gnn_dropout: float = 0.0
    dim_hidden: int = 96
    heads: int = 4
    encoder_channels: int = 64
    encoder_dilations: tuple[int, ...] = (1, 2, 1, 2)
    encoder_group_norm_groups: int = 8
    action_embedding_dim: int = 16
    processor_rounds: int = 4
    activation: str = field(default="silu", kw_only=True)
    coordination_scale_init: float = 0.05

    def __post_init__(self) -> None:
        nn.Module.__init__(self)
        self.feature_channels = tuple(normalise_channels(self.feature_channels))
        self.obs_radius = _positive_integer("obs_radius", self.obs_radius)
        self.dim_hidden = _positive_integer("dim_hidden", self.dim_hidden)
        self.heads = _positive_integer("heads", self.heads)
        self.edge_dim = _positive_integer("edge_dim", self.edge_dim)
        self.num_classes = _positive_integer("num_classes", self.num_classes)
        self.encoder_channels = _positive_integer(
            "encoder_channels", self.encoder_channels
        )
        self.encoder_group_norm_groups = _positive_integer(
            "encoder_group_norm_groups", self.encoder_group_norm_groups
        )
        self.action_embedding_dim = _positive_integer(
            "action_embedding_dim", self.action_embedding_dim
        )
        self.processor_rounds = _positive_integer(
            "processor_rounds", self.processor_rounds
        )
        self.encoder_dilations = tuple(
            _positive_integer("encoder dilation", dilation)
            for dilation in self.encoder_dilations
        )
        if not self.encoder_dilations:
            raise ValueError("encoder_dilations must not be empty")
        if self.dim_hidden % self.heads:
            raise ValueError("dim_hidden must be divisible by heads")
        if self.encoder_channels % self.encoder_group_norm_groups:
            raise ValueError(
                "encoder_channels must be divisible by encoder_group_norm_groups"
            )
        if self.edge_dim != 3:
            raise ValueError("edge_dim must be 3 for existing graph features")
        if self.num_classes != len(POGEMA_ACTION_DELTAS):
            raise ValueError("num_classes must be 5 for Pogema actions")
        if "cost_to_go" not in self.feature_channels:
            raise ValueError("feature_channels must include cost_to_go")
        if (
            isinstance(self.coordination_scale_init, bool)
            or not isinstance(self.coordination_scale_init, Real)
            or not torch.isfinite(torch.tensor(float(self.coordination_scale_init)))
            or self.coordination_scale_init < 0
        ):
            raise ValueError("coordination_scale_init must be finite and nonnegative")
        if not 0.0 <= self.gnn_dropout <= 1.0:
            raise ValueError("gnn_dropout must be in [0, 1]")

        self.spatial_encoder = CompactSpatialEncoder(
            in_channels=self.num_channels,
            channels=self.encoder_channels,
            dilations=self.encoder_dilations,
            groups=self.encoder_group_norm_groups,
            activation=self.activation,
        )
        self.action_tokenizer = ActionTokenizer(
            spatial_channels=self.encoder_channels,
            token_dim=self.dim_hidden,
            action_embedding_dim=self.action_embedding_dim,
            obs_radius=self.obs_radius,
            cost_channel_index=self.feature_channels.index("cost_to_go"),
            activation=self.activation,
        )
        self.processor = RecurrentActionProcessor(
            token_dim=self.dim_hidden,
            heads=self.heads,
            edge_dim=self.edge_dim,
            rounds=self.processor_rounds,
            dropout=self.gnn_dropout,
        )
        self.local_head = nn.Linear(self.dim_hidden, 1)
        self.coordination_head = nn.Linear(self.dim_hidden, 1)
        self.coordination_scale = nn.Parameter(
            torch.tensor(float(self.coordination_scale_init))
        )

    @property
    def num_channels(self) -> int:
        return len(self.feature_channels)

    def forward(self, data, **_) -> torch.Tensor:
        observations = data["x"]
        spatial_features = self.spatial_encoder(observations)
        initial_tokens = self.action_tokenizer(spatial_features, observations)
        action_edge_index, action_edge_attr = expand_action_graph(
            data["edge_index"],
            data["edge_attr"],
            observations.size(0),
        )
        processed_tokens = self.processor(
            initial_tokens,
            action_edge_index,
            action_edge_attr,
        )
        local_logits = self.local_head(initial_tokens)
        coordination_logits = self.coordination_head(processed_tokens)
        return (local_logits + self.coordination_scale * coordination_logits).squeeze(
            -1
        )
