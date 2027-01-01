"""Content-adaptive coordinate sampling for multi-scale feature fusion."""

from typing import Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class DynamicCoordinateSampler(nn.Module):
    """Predict bounded source-coordinate offsets and sample a target grid.

    The offset head is zero-initialized, so the initial operation is exactly
    bilinear interpolation with ``align_corners=False``.  The module predicts
    offsets at the source resolution and resizes the offset field to the
    requested target resolution before sampling.
    """

    def __init__(self, channels: int, max_offset: float = 1.0) -> None:
        super().__init__()
        if not isinstance(channels, int) or isinstance(channels, bool) \
                or channels <= 0:
            raise ValueError('channels must be a positive integer')
        if max_offset < 0:
            raise ValueError('max_offset must be non-negative')
        self.channels = channels
        self.max_offset = float(max_offset)
        hidden_channels = max(8, min(channels, 32))
        self.offset = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 2, 3, padding=1))
        nn.init.zeros_(self.offset[-1].weight)
        nn.init.zeros_(self.offset[-1].bias)

    def forward(self, features: Tensor,
                target_size: Sequence[int]) -> Tensor:
        if features.ndim != 4 or features.shape[1] != self.channels:
            raise ValueError(
                f'features must have shape (B, {self.channels}, H, W)')
        if len(target_size) != 2 or any(
                not isinstance(size, int) or isinstance(size, bool) or size <= 0
                for size in target_size):
            raise ValueError('target_size must contain two positive integers')
        target_height, target_width = int(target_size[0]), int(target_size[1])
        if features.shape[-2:] == (target_height, target_width):
            return features

        source_height, source_width = features.shape[-2:]
        offset = self.offset(features)
        offset = F.interpolate(
            offset, size=(target_height, target_width), mode='bilinear',
            align_corners=False)
        offset = torch.tanh(offset) * self.max_offset

        dtype = features.dtype
        y = (torch.arange(target_height, device=features.device,
                          dtype=dtype) + 0.5) / target_height
        x = (torch.arange(target_width, device=features.device,
                          dtype=dtype) + 0.5) / target_width
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        base_grid = torch.stack((xx, yy), dim=-1).unsqueeze(0)
        normalized_offset = torch.stack((
            offset[:, 0] * (1.0 / source_width),
            offset[:, 1] * (1.0 / source_height)), dim=-1)
        grid = (base_grid + normalized_offset) * 2.0 - 1.0
        return F.grid_sample(
            features, grid, mode='bilinear', align_corners=False,
            padding_mode='border')
