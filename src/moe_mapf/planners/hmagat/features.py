"""Exact HMAGAT hypergraph input construction.

Adapted from ``proroklab/hmagat`` at commit
``f664ae816c7f926606c2b22eef2cb8d92878acf3`` (MIT), files
``hmagat/imitation_dataset_pyg.py`` (``MAPFHypergraphDataset.__getitem__``),
``hmagat/runtime_data_generation.py`` and ``hmagat/generate_target_vec.py``.

The node features are the four-channel padded MAGAT+ encoding, reused verbatim;
HMAGAT differs only in replacing the pairwise communication graph with a
directed hypergraph and in measuring edge attributes from the hyperedge centre
rather than from the receiving agent.
"""

from __future__ import annotations

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.utils import scatter

from moe_mapf.planners.grid_utils import read_global_mapf_state
from moe_mapf.planners.hmagat.hypergraph import KMeansHyperedgeGenerator
from moe_mapf.planners.hmagat.observation import (
    build_magat_plus_node_features,
    magat_plus_distance_tables,
)

HMAGAT_OBS_RADIUS = 5
HMAGAT_COMMUNICATION_RADIUS = 7.0


class HMAGATHypergraphData(Data):
    """Keeps hyperedge indices correct if several instances are ever batched."""

    def __inc__(self, key, value, *args, **kwargs):
        if key == "edge_index_dst" or key == "hton_edge_index_src":
            return self.num_hyperedges
        if key == "edge_index_src" or key == "hton_edge_index_dst":
            return self.num_nodes
        return super().__inc__(key, value, *args, **kwargs)


def build_hmagat_hypergraph(
    observations: list[dict],
    *,
    hyperedge_generator: KMeansHyperedgeGenerator,
    distance_tables: np.ndarray | None = None,
) -> HMAGATHypergraphData:
    """Build the four-channel HMAGAT hypergraph input from MAPF observations."""
    obstacles, positions, targets = read_global_mapf_state(observations)
    tables = (
        magat_plus_distance_tables(obstacles, targets)
        if distance_tables is None
        else distance_tables
    )

    node_features = build_magat_plus_node_features(
        observations,
        distance_tables=tables,
        positions=positions,
        targets=targets,
    )

    (tail, head), (hyperedge, owner) = hyperedge_generator(positions)
    edge_index_src = torch.tensor(tail, dtype=torch.long)
    edge_index_dst = torch.tensor(head, dtype=torch.long)
    hton_edge_index_src = torch.tensor(hyperedge, dtype=torch.long)
    hton_edge_index_dst = torch.tensor(owner, dtype=torch.long)
    num_hyperedges = int(hton_edge_index_src.numel())

    agent_positions = torch.from_numpy(positions).to(torch.float32)
    centres = scatter(
        agent_positions[hton_edge_index_dst],
        hton_edge_index_src,
        dim=0,
        dim_size=num_hyperedges,
        reduce="mean",
    )
    offsets = agent_positions[edge_index_src] - centres[edge_index_dst]
    edge_attr = torch.cat(
        (offsets, offsets.abs().sum(dim=-1, keepdim=True)),
        dim=-1,
    )

    target_vec = torch.from_numpy((targets - positions).astype(np.float32, copy=False))

    return HMAGATHypergraphData(
        x=node_features,
        edge_index_src=edge_index_src,
        edge_index_dst=edge_index_dst,
        hton_edge_index_src=hton_edge_index_src,
        hton_edge_index_dst=hton_edge_index_dst,
        edge_attr=edge_attr,
        target_vec=target_vec,
        num_hyperedges=num_hyperedges,
    )
