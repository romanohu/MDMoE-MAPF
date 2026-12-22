from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# CNN encoder (MAGAT+ / feature/restart)
# --------------------------------------------------------------------------- #
class _CNNEncoder(nn.Module):
    """MAGAT+ CNN used by ``feature/restart``.

    A max-pool follows convolution indices 0, 2, 4, ...; every convolution and
    compression layer is followed by ReLU.  Attribute names intentionally
    match the restart implementation so encoder weights have the same layout.
    """

    def __init__(
        self,
        *,
        num_channels: Sequence[int],
        num_strides: Sequence[int],
        conv_width: int,
        conv_height: int,
        max_pool_filter_taps: int,
        max_pool_stride: int,
        embedding_sizes: Sequence[int],
        batch_norm: bool,
    ) -> None:
        super().__init__()
        if max_pool_filter_taps <= 0 or max_pool_stride <= 0:
            raise ValueError("CNN max-pool size and stride must be positive")

        convs: list[nn.Module] = []
        batch_norms: list[nn.Module] = []
        width, height = int(conv_width), int(conv_height)
        for index, (in_channels, out_channels, stride) in enumerate(
            zip(num_channels[:-1], num_channels[1:], num_strides)
        ):
            if stride <= 0:
                raise ValueError("CNN strides must be positive")
            convs.append(
                nn.Conv2d(
                    in_channels=int(in_channels),
                    out_channels=int(out_channels),
                    kernel_size=3,
                    stride=int(stride),
                    padding=1,
                    bias=True,
                )
            )
            batch_norms.append(
                nn.BatchNorm2d(int(out_channels)) if batch_norm else nn.Identity()
            )

            width = (width - 3 + 2) // int(stride) + 1
            height = (height - 3 + 2) // int(stride) + 1
            if index % 2 == 0:
                width = (width - max_pool_filter_taps) // max_pool_stride + 1
                height = (height - max_pool_filter_taps) // max_pool_stride + 1
            if width <= 0 or height <= 0:
                raise ValueError(
                    "CNN convolution/pooling configuration collapses the FOV"
                )

        self.convs = nn.ModuleList(convs)
        self.batch_norms = nn.ModuleList(batch_norms)
        self.nMaxPoolFilterTaps = int(max_pool_filter_taps)
        self.numMaxPoolStride = int(max_pool_stride)

        compression_sizes = [int(num_channels[-1]) * width * height]
        compression_sizes.extend(int(value) for value in embedding_sizes)
        self.compress_mlp = nn.ModuleList(
            nn.Linear(compression_sizes[i], compression_sizes[i + 1], bias=True)
            for i in range(len(compression_sizes) - 1)
        )

    def reset_parameters(self) -> None:
        for conv in self.convs:
            conv.reset_parameters()
        for batch_norm in self.batch_norms:
            if hasattr(batch_norm, "reset_parameters"):
                batch_norm.reset_parameters()
        for linear in self.compress_mlp:
            linear.reset_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for index, (conv, batch_norm) in enumerate(zip(self.convs, self.batch_norms)):
            x = torch.relu(batch_norm(conv(x)))
            if index % 2 == 0:
                x = F.max_pool2d(
                    x,
                    kernel_size=self.nMaxPoolFilterTaps,
                    stride=self.numMaxPoolStride,
                )
        x = x.flatten(1)
        for linear in self.compress_mlp:
            x = torch.relu(linear(x))
        return x
