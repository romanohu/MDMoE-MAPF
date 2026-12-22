"""Checkpoint-exact ResNet FOV encoder adapted from proroklab/lagat (MIT)."""

from __future__ import annotations

import math

import torch.nn.functional as F
from torch import nn


def _conv3x3(in_channels, out_channels, stride=1):
    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size=3,
        stride=stride,
        padding=1,
        bias=False,
    )


class _BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = _conv3x3(in_channels, out_channels, stride)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = _conv3x3(out_channels, out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if stride != 1 or in_channels != out_channels
            else None
        )

    def forward(self, x):
        residual = x if self.downsample is None else self.downsample(x)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.relu(x + residual)


class _ResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(4, 32, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = nn.Sequential(_BasicBlock(32, 32, stride=2))
        self.layer2 = nn.Sequential(_BasicBlock(32, 64))
        self.layer3 = nn.Sequential(_BasicBlock(64, 128))
        self.avgpool = nn.AvgPool2d(2)
        self.fc = nn.Conv2d(128, 128, 1, bias=True)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                fan_out = (
                    module.kernel_size[0] * module.kernel_size[1] * module.out_channels
                )
                module.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            elif isinstance(module, nn.BatchNorm2d):
                module.weight.data.fill_(1)
                module.bias.data.zero_()

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return self.fc(self.avgpool(x))


class MAGATPlusNodeEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.resnet = _ResNet()
        self.dropout = nn.Dropout(0.2)
        self.lin = nn.Linear(1152, 128)
        self.compressMLP = nn.ModuleList([nn.Linear(128, 128)])

    def forward(self, x):
        x = self.dropout(self.resnet(x)).reshape(x.shape[0], -1)
        x = self.lin(x)
        for layer in self.compressMLP:
            x = F.relu(layer(x))
        return x
