from itertools import pairwise

import torch
from torch import nn

from .config import NUM_CLASSES, Config


class MedNeXtBlock(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, kernel: int, scale: str = "same"
    ):
        super().__init__()
        padding = kernel // 2
        if scale == "down":
            spatial = nn.Conv3d(
                in_channels,
                in_channels,
                kernel,
                stride=2,
                padding=padding,
                groups=in_channels,
            )
            skip = nn.Conv3d(in_channels, out_channels, 1, stride=2)
        elif scale == "up":
            spatial = nn.ConvTranspose3d(
                in_channels,
                in_channels,
                kernel,
                stride=2,
                padding=padding,
                output_padding=1,
                groups=in_channels,
            )
            skip = nn.ConvTranspose3d(
                in_channels, out_channels, 1, stride=2, output_padding=1
            )
        else:
            spatial = nn.Conv3d(
                in_channels, in_channels, kernel, padding=padding, groups=in_channels
            )
            skip = nn.Identity()
        self.branch = nn.Sequential(
            spatial,
            nn.GroupNorm(1, in_channels),
            nn.Conv3d(in_channels, 2 * in_channels, 1),
            nn.GELU(),
            nn.Conv3d(2 * in_channels, out_channels, 1),
        )
        self.skip = skip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.branch(x) + self.skip(x)


class CoordMedNeXt(nn.Module):
    """Four-resolution 3D MedNeXt with one 37-logit output head."""

    def __init__(self, config: Config):
        super().__init__()
        widths = [config.base_channels * 2**level for level in range(4)]
        kernel = config.kernel_size
        self.stem = nn.Conv3d(4 if config.coordinates else 1, widths[0], 1)
        self.encoders = nn.ModuleList(
            MedNeXtBlock(width, width, kernel) for width in widths[:-1]
        )
        pairs = list(pairwise(widths))
        self.down = nn.ModuleList(
            MedNeXtBlock(low, high, kernel, "down") for low, high in pairs
        )
        self.bottleneck = nn.Sequential(
            *(MedNeXtBlock(widths[-1], widths[-1], kernel) for _ in range(2))
        )
        self.up = nn.ModuleList(
            MedNeXtBlock(high, low, kernel, "up") for low, high in reversed(pairs)
        )
        self.decoders = nn.ModuleList(
            MedNeXtBlock(width, width, kernel) for width in reversed(widths[:-1])
        )
        self.head = nn.Conv3d(widths[0], NUM_CLASSES, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        skips = []
        for encoder, down in zip(self.encoders, self.down):
            x = encoder(x)
            skips.append(x)
            x = down(x)
        x = self.bottleneck(x)
        for up, decoder, skip in zip(self.up, self.decoders, reversed(skips)):
            x = decoder(up(x) + skip)
        return self.head(x)
