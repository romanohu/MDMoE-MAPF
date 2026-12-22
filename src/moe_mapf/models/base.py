"""CNN/GATv2 MAGAT policy and strict checkpoint I/O."""

from collections.abc import Mapping, Sequence as AbstractSequence
from dataclasses import dataclass, fields
from pathlib import Path

import torch
import torch.nn as nn
import torch_geometric
import yaml

from ..features import DEFAULT_CHANNELS, normalise_channels
from .encoders_extra import _CNNEncoder


def _to_plain_yaml(value):
    """Recursively detach checkpoint metadata from Hydra container types.

    Hydra list overrides can remain OmegaConf containers at save time.
    Treating generic mapping/sequence containers as plain Python values keeps
    checkpoint fields serialisable.
    """
    if isinstance(value, Mapping):
        return {str(key): _to_plain_yaml(item) for key, item in value.items()}
    if isinstance(value, AbstractSequence) and not isinstance(
        value, (str, bytes, bytearray)
    ):
        return [_to_plain_yaml(item) for item in value]
    return value


def build_mlp_decoder(
    dim_hidden: int, num_layers: int, num_classes: int, expansion: int = 1
) -> nn.Sequential:
    """MLP decoder mapping node embeddings to action logits."""
    inner = dim_hidden * expansion
    layers: list[nn.Module] = []
    for i in range(num_layers):
        layers += [nn.Linear(dim_hidden if i == 0 else inner, inner), nn.ReLU()]
    layers.append(nn.Linear(inner if num_layers > 0 else dim_hidden, num_classes))
    return nn.Sequential(*layers)


class SaveReconstructMixin:
    """Weights and a plain-YAML sidecar describing the exact architecture."""

    def hyperparameters(self) -> dict:
        return {
            field.name: _to_plain_yaml(getattr(self, field.name))
            for field in fields(self) if field.init
        }

    def save(self, filename: Path | str) -> None:
        torch.save(self.state_dict(), filename)
        with open(f"{filename}_hypra.yaml", "w") as f:
            yaml.safe_dump(_to_plain_yaml(self.hyperparameters()), f)

    @classmethod
    def reconstruct(cls, fpath: Path | str, device: str = "cpu", **kwargs):
        with open(f"{fpath}_hypra.yaml") as f:
            hypra = yaml.safe_load(f)
        model = cls(**{**hypra, **kwargs})
        model.load_state_dict(torch.load(fpath, map_location=device, weights_only=True))
        return model.to(device)


@dataclass(eq=False, repr=False)
class MAGATPlanner(SaveReconstructMixin, nn.Module):
    obs_radius: int = 5
    dim_hidden: int = 256
    num_gnn_layers: int = 3
    num_decoder_layers: int = 2
    heads: int = 4
    edge_dim: int = 3
    num_classes: int = 5
    feature_channels: tuple[str, ...] = DEFAULT_CHANNELS
    cnn_hidden_channels: tuple[int, ...] = (32, 32, 64, 64, 128)
    batch_norm: bool = False
    nMaxPoolFilterTaps: int = 2
    numMaxPoolStride: int = 2
    cnn_num_strides: tuple[int, ...] | None = None
    gnn_dropout: float = 0.0
    gnn_hidden_channels: int = 64

    def __post_init__(self) -> None:
        nn.Module.__init__(self)
        self.feature_channels = tuple(normalise_channels(self.feature_channels))
        self.cnn_hidden_channels = tuple(int(value) for value in self.cnn_hidden_channels)
        if self.cnn_num_strides is not None:
            self.cnn_num_strides = tuple(int(value) for value in self.cnn_num_strides)
        if self.heads <= 0 or self.dim_hidden % self.heads:
            raise ValueError("dim_hidden must be divisible by positive heads")
        if self.gnn_hidden_channels <= 0 or self.gnn_hidden_channels % self.heads:
            raise ValueError("gnn_hidden_channels must be positive and divisible by heads")
        strides = (
            (1,) * len(self.cnn_hidden_channels)
            if self.cnn_num_strides is None else self.cnn_num_strides
        )
        if not self.cnn_hidden_channels or len(strides) != len(self.cnn_hidden_channels):
            raise ValueError("CNN channels and strides must have the same nonzero length")
        side = 2 * self.obs_radius + 1
        self.encoder = _CNNEncoder(
            num_channels=(self.num_channels, *self.cnn_hidden_channels),
            num_strides=strides,
            conv_width=side,
            conv_height=side,
            max_pool_filter_taps=self.nMaxPoolFilterTaps,
            max_pool_stride=self.numMaxPoolStride,
            embedding_sizes=(self.dim_hidden,),
            batch_norm=self.batch_norm,
        )
        self.gnn = torch_geometric.nn.models.GAT(
            in_channels=self.dim_hidden,
            hidden_channels=self.gnn_hidden_channels,
            num_layers=self.num_gnn_layers,
            out_channels=self.dim_hidden,
            v2=True,
            edge_dim=self.edge_dim,
            add_self_loops=False,
            heads=self.heads,
            concat=True,
            dropout=self.gnn_dropout,
        )
        self.decoder = build_mlp_decoder(
            self.dim_hidden, self.num_decoder_layers, self.num_classes
        )

    @property
    def num_channels(self) -> int:
        return len(self.feature_channels)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def communicate(self, x_enc, edge_index, edge_attr) -> torch.Tensor:
        return self.gnn(x_enc, edge_index=edge_index, edge_attr=edge_attr)

    def decode(self, h: torch.Tensor) -> torch.Tensor:
        return self.decoder(h)

    def features(self, data) -> torch.Tensor:
        x_enc = self.encode(data["x"])
        return self.communicate(x_enc, data["edge_index"], data["edge_attr"]) + x_enc

    def forward(self, data, **_) -> torch.Tensor:
        return self.decode(self.features(data))
