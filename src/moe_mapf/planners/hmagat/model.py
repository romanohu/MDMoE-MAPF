"""Checkpoint-exact HMAGAT network (hypergraph multi-agent attention).

Adapted from ``proroklab/hmagat`` at commit
``f664ae816c7f926606c2b22eef2cb8d92878acf3`` (MIT), files
``hmagat/modules/agents.py``, ``hmagat/modules/model/gnn.py`` and
``hmagat/modules/model/gnn_magat_pyg.py``.

The released checkpoint uses ``cnn_mode=ResNetLarge_withMLP``, the same
FOV encoder as official MAGAT+, so
:class:`~moe_mapf.planners.hmagat.encoder.MAGATPlusNodeEncoder` is reused
verbatim.  The only architectural difference is that every communication layer
is a :class:`DirectionalHMAGATLayer`: agents send messages to the hyperedges
they belong to, and each hyperedge sends one message back to its head agent.

This is an inference-only extraction; training code is not included.
"""

from __future__ import annotations

from typing import Mapping

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import MessagePassing
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.nn.inits import zeros
from torch_geometric.utils import scatter, softmax

from moe_mapf.planners.hmagat.encoder import MAGATPlusNodeEncoder

HMAGAT_ACTIONS = 5
HMAGAT_CHANNELS = 4
HMAGAT_FOV = 13
HMAGAT_HIDDEN = 128
HMAGAT_EDGE_DIM = 3
HMAGAT_LAYERS = 3
HMAGAT_HEADS = 1


class HMAGATBipartiteGATConv(MessagePassing):
    """Bipartite multiplicative GATv2 message passing used by both directions.

    This is upstream ``MAGATMultiplicativeConv`` restricted to the configuration
    the released checkpoint uses: a source/target pair of node features,
    ``concat=True``, ``add_self_loops=False`` and no edge weights.
    """

    def __init__(
        self,
        in_channels: tuple[int, int],
        out_channels: int,
        *,
        heads: int = HMAGAT_HEADS,
        negative_slope: float = 0.2,
        dropout: float = 0.0,
        edge_dim: int = HMAGAT_HIDDEN,
        residual: bool = False,
        bias: bool = True,
        share_projections: bool = False,
    ) -> None:
        super().__init__(aggr="add", node_dim=0)
        source_channels, target_channels = in_channels
        self.in_channels = target_channels
        self.out_channels = out_channels
        self.heads = heads
        self.negative_slope = negative_slope
        self.dropout = dropout
        self.edge_dim = edge_dim
        self.share_projections = share_projections

        self.lin_src = Linear(
            source_channels,
            heads * out_channels,
            bias=False,
            weight_initializer="glorot",
        )
        # Upstream sets same_lins_for_src_and_dst=True for the node->hyperedge
        # direction, aliasing one module under both names.  The checkpoint
        # therefore stores the tensor twice and the alias must be reproduced.
        self.lin_dst = (
            self.lin_src
            if share_projections
            else Linear(
                target_channels,
                heads * out_channels,
                bias=False,
                weight_initializer="glorot",
            )
        )
        self.lin_att = Linear(
            source_channels,
            heads * target_channels,
            bias=False,
            weight_initializer="glorot",
        )
        # Both directions are constructed with edge_dim even though the
        # hyperedge->node direction is always called with edge_attr=None; the
        # unused projections are still present in the official checkpoint.
        self.lin_edge = Linear(
            edge_dim,
            heads * out_channels,
            bias=False,
            weight_initializer="glorot",
        )
        self.lin_att_edge = Linear(
            edge_dim,
            heads * target_channels,
            bias=False,
            weight_initializer="glorot",
        )
        self.res = (
            Linear(
                target_channels,
                heads * out_channels,
                bias=False,
                weight_initializer="glorot",
            )
            if residual
            else None
        )
        self.bias = nn.Parameter(torch.empty(heads * out_channels)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        super().reset_parameters()
        self.lin_src.reset_parameters()
        if not self.share_projections:
            self.lin_dst.reset_parameters()
        self.lin_att.reset_parameters()
        self.lin_edge.reset_parameters()
        self.lin_att_edge.reset_parameters()
        if self.res is not None:
            self.res.reset_parameters()
        zeros(self.bias)

    def forward(self, x, edge_index, edge_attr, size):
        heads, channels = self.heads, self.out_channels
        x_src, x_dst = x
        residual = self.res(x_dst) if self.res is not None else None

        projected_src = self.lin_src(x_src).view(-1, heads, channels)
        projected_dst = self.lin_dst(x_dst).view(-1, heads, channels)

        alpha = self.edge_updater(
            edge_index,
            alpha=(x_src, x_dst),
            edge_attr=edge_attr,
            size=size,
        )
        encoded_edge = (
            self.lin_edge(edge_attr).view(-1, heads, channels)
            if edge_attr is not None
            else None
        )
        out = self.propagate(
            edge_index,
            x=(projected_src, projected_dst),
            alpha=alpha,
            edge_attr=encoded_edge,
            size=size,
        ).view(-1, heads * channels)

        if residual is not None:
            out = out + residual
        if self.bias is not None:
            out = out + self.bias
        return out

    def edge_update(self, alpha_j, alpha_i, edge_attr, index, ptr, dim_size):
        edge_count = alpha_i.shape[0]
        alpha_i = alpha_i.reshape(edge_count, self.in_channels, 1)
        alpha_j = self.lin_att(alpha_j).reshape(
            edge_count, self.heads, self.in_channels
        )
        if edge_attr is not None:
            alpha_j = alpha_j + self.lin_att_edge(edge_attr).reshape(
                edge_count, self.heads, self.in_channels
            )
        alpha = torch.bmm(alpha_j, alpha_i).squeeze(-1)
        if index.numel() == 0:
            return alpha
        alpha = F.leaky_relu(alpha, self.negative_slope)
        alpha = softmax(alpha, index, ptr, dim_size)
        return F.dropout(alpha, p=self.dropout, training=self.training)

    def message(self, x_j, alpha, edge_attr):
        if edge_attr is not None:
            x_j = x_j + edge_attr
        return alpha.unsqueeze(-1) * x_j

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"{type(self).__name__}({self.in_channels}, {self.out_channels}, "
            f"heads={self.heads})"
        )


class DirectionalHMAGATLayer(nn.Module):
    """One directed-hypergraph communication layer: node -> hyperedge -> node."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        heads: int = HMAGAT_HEADS,
        edge_dim: int = HMAGAT_HIDDEN,
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.node_to_hyperedge = HMAGATBipartiteGATConv(
            (in_channels, in_channels),
            out_channels,
            heads=heads,
            edge_dim=edge_dim,
            residual=False,
            bias=False,
            share_projections=True,
        )
        self.hyperedge_to_node = HMAGATBipartiteGATConv(
            (out_channels * heads, in_channels),
            out_channels,
            heads=heads,
            edge_dim=edge_dim,
            residual=residual,
            bias=True,
        )

    def forward(
        self,
        x,
        edge_index_src,
        edge_index_dst,
        hton_edge_index_src,
        hton_edge_index_dst,
        edge_attr,
        num_hyperedges: int,
    ):
        num_nodes = x.shape[0]
        # A hyperedge is seeded with the feature of the agent that heads it.
        hyperedge_attr = scatter(
            x[hton_edge_index_dst],
            hton_edge_index_src,
            dim=0,
            dim_size=num_hyperedges,
            reduce="mean",
        )
        hyperedge_attr = self.node_to_hyperedge(
            (x, hyperedge_attr),
            torch.stack((edge_index_src, edge_index_dst), dim=0),
            edge_attr,
            (num_nodes, num_hyperedges),
        )
        return self.hyperedge_to_node(
            (hyperedge_attr, x),
            torch.stack((hton_edge_index_src, hton_edge_index_dst), dim=0),
            None,
            (num_hyperedges, num_nodes),
        )


class _HMAGATLayerWrapper(nn.Module):
    """Preserves the upstream ``graph_convs.<i>.gnn`` checkpoint nesting."""

    def __init__(self, gnn: DirectionalHMAGATLayer) -> None:
        super().__init__()
        self.gnn = gnn

    def forward(self, x, hypergraph, edge_attr):
        return self.gnn(
            x,
            hypergraph["edge_index_src"],
            hypergraph["edge_index_dst"],
            hypergraph["hton_edge_index_src"],
            hypergraph["hton_edge_index_dst"],
            edge_attr,
            int(hypergraph["num_hyperedges"]),
        )


class _HMAGATCommunication(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.graph_convs = nn.ModuleList(
            [
                _HMAGATLayerWrapper(
                    DirectionalHMAGATLayer(HMAGAT_HIDDEN, HMAGAT_HIDDEN)
                )
                for _ in range(HMAGAT_LAYERS)
            ]
        )

    def forward(self, x, hypergraph, edge_attr):
        for layer in self.graph_convs:
            x = F.relu(layer(x, hypergraph, edge_attr))
        return x


class OfficialHMAGATNet(nn.Module):
    """The released ``DirectionalHMAGAT`` policy at its published settings."""

    def __init__(self) -> None:
        super().__init__()
        self.cnn = MAGATPlusNodeEncoder()
        self.edge_attr_cnn = nn.Sequential(
            nn.Linear(HMAGAT_EDGE_DIM, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, HMAGAT_HIDDEN),
        )
        self.gnn = _HMAGATCommunication()
        self.actionsMLP = nn.ModuleList(
            [
                nn.Linear(HMAGAT_HIDDEN, HMAGAT_HIDDEN),
                nn.Linear(HMAGAT_HIDDEN, HMAGAT_ACTIONS),
            ]
        )

    def forward(self, node_features: torch.Tensor, hypergraph: Mapping) -> torch.Tensor:
        encoded = self.cnn(node_features)
        edge_attr = hypergraph["edge_attr"]
        # Upstream drops the edge encoding entirely when no incidence edge
        # exists, so the attention falls back to plain feature products.
        encoded_edge = (
            self.edge_attr_cnn(edge_attr)
            if edge_attr is not None and edge_attr.shape[0] > 0
            else None
        )
        communicated = self.gnn(encoded, hypergraph, encoded_edge)
        logits = F.relu(self.actionsMLP[0](communicated))
        if self.training:
            logits = F.dropout(logits, p=0.2)
        return self.actionsMLP[1](logits)
