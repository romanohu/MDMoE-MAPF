"""Observation routers for expert pools."""

import torch
import torch.nn as nn


class MLPRouter(nn.Module):
    """Routes on the raw per-agent FOV observation via a flatten+MLP."""

    def __init__(
        self,
        num_channels: int,
        obs_radius: int,
        num_experts: int,
        dim_hidden: int = 128,
        num_layers: int = 2,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        if activation not in ("relu", "silu"):
            raise ValueError("linear router activation must be relu or silu")
        side = obs_radius * 2 + 1
        layers: list[nn.Module] = [nn.Flatten(1)]
        in_dim = num_channels * side * side
        for _ in range(num_layers):
            layers += [nn.Linear(in_dim, dim_hidden), nn.SiLU() if activation == "silu" else nn.ReLU()]
            in_dim = dim_hidden
        layers.append(nn.Linear(in_dim, num_experts))
        self.net = nn.Sequential(*layers)

    def forward(
        self,
        data,
        expert_logits=None,
        gate_temperature=None,
        **_,
    ) -> torch.Tensor:
        return self.net(data["x"])
