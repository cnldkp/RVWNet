"""Stage-specific anisotropic multilevel Haar frequency refinement."""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint


def _haar2d(x: Tensor):
    x00, x01 = x[..., 0::2, 0::2], x[..., 0::2, 1::2]
    x10, x11 = x[..., 1::2, 0::2], x[..., 1::2, 1::2]
    return ((x00 + x01 + x10 + x11) * 0.5,
            (x00 - x01 + x10 - x11) * 0.5,
            (x00 + x01 - x10 - x11) * 0.5,
            (x00 - x01 - x10 + x11) * 0.5)


def _ihaar2d(ll, lh, hl, hh):
    out = ll.new_empty((*ll.shape[:-2], ll.shape[-2] * 2, ll.shape[-1] * 2))
    out[..., 0::2, 0::2] = (ll + lh + hl + hh) * 0.5
    out[..., 0::2, 1::2] = (ll - lh + hl - hh) * 0.5
    out[..., 1::2, 0::2] = (ll + lh - hl - hh) * 0.5
    out[..., 1::2, 1::2] = (ll - lh - hl + hh) * 0.5
    return out


def _haar_h(x: Tensor):
    even, odd = x[..., 0::2], x[..., 1::2]
    return (even + odd) * 0.7071067811865476, (even - odd) * 0.7071067811865476


def _ihaar_h(low: Tensor, high: Tensor):
    out = low.new_empty((*low.shape[:-1], low.shape[-1] * 2))
    out[..., 0::2] = (low + high) * 0.7071067811865476
    out[..., 1::2] = (low - high) * 0.7071067811865476
    return out


def _haar_v(x: Tensor):
    even, odd = x[..., 0::2, :], x[..., 1::2, :]
    return (even + odd) * 0.7071067811865476, (even - odd) * 0.7071067811865476


def _ihaar_v(low: Tensor, high: Tensor):
    out = low.new_empty((*low.shape[:-2], low.shape[-2] * 2, low.shape[-1]))
    out[..., 0::2, :] = (low + high) * 0.7071067811865476
    out[..., 1::2, :] = (low - high) * 0.7071067811865476
    return out


def _append_circular_width(x: Tensor, amount: int) -> Tensor:
    if amount <= 0:
        return x
    width = x.shape[-1]
    indices = torch.arange(amount, device=x.device) % width
    return torch.cat((x, x.index_select(-1, indices)), dim=-1)


def _append_reflect_height(x: Tensor, amount: int) -> Tensor:
    if amount <= 0:
        return x
    height = x.shape[-2]
    if height <= 1:
        return torch.cat((x, x.expand(*x.shape[:-2], amount, x.shape[-1])), dim=-2)
    period = 2 * (height - 1)
    indices = torch.arange(height, height + amount, device=x.device) % period
    indices = torch.where(indices < height, indices, period - indices)
    return torch.cat((x, x.index_select(-2, indices)), dim=-2)


class AnisotropicWaveletContext(nn.Module):
    """Residual Haar pyramid with independent height/width decomposition levels."""

    def __init__(self,
                 channels: int,
                 wavelet_channels: Optional[int] = None,
                 levels: Tuple[int, int] = (1, 1),
                 use_checkpoint: bool = False) -> None:
        super().__init__()
        if channels <= 0:
            raise ValueError('channels must be positive')
        if (len(levels) != 2 or any(not isinstance(v, int) or v <= 0
                                    for v in levels)):
            raise ValueError('levels must contain two positive integers')
        self.channels = int(channels)
        self.wavelet_channels = int(wavelet_channels or channels)
        self.levels = (int(levels[0]), int(levels[1]))
        self.use_checkpoint = bool(use_checkpoint)
        self.effective_window = (2**self.levels[0], 2**self.levels[1])
        self.input_projection = nn.Conv2d(
            self.channels, self.wavelet_channels, 1, bias=False)
        self.low_update = nn.Sequential(
            nn.Conv2d(self.wavelet_channels, self.wavelet_channels, 3, padding=1,
                      bias=False), nn.GELU())
        self.detail_updates = nn.ModuleList()
        for level in range(max(self.levels)):
            if level < min(self.levels):
                self.detail_updates.append(
                    nn.Sequential(nn.Conv2d(self.wavelet_channels * 3,
                                             self.wavelet_channels * 3, 3,
                                             padding=1, groups=1, bias=False),
                                  nn.GELU()))
            elif level < self.levels[1]:
                self.detail_updates.append(
                    nn.Sequential(nn.Conv2d(self.wavelet_channels,
                                             self.wavelet_channels, 3,
                                             padding=1, bias=False), nn.GELU()))
            else:
                self.detail_updates.append(
                    nn.Sequential(nn.Conv2d(self.wavelet_channels,
                                             self.wavelet_channels, 3,
                                             padding=1, bias=False), nn.GELU()))
        self.output_projection = nn.Conv2d(
            self.wavelet_channels, self.channels, 1, bias=False)
        self.fusion = nn.Sequential(
            nn.Conv2d(self.channels * 2, self.channels, 1, bias=False),
            nn.GELU())
        self.residual_scale = nn.Parameter(torch.zeros(()))

    def forward(self, features: Tensor, occupancy: Tensor) -> Tensor:
        if features.ndim != 4 or features.shape[1] != self.channels:
            raise ValueError('features has an invalid shape')
        if occupancy.ndim != 4 or occupancy.shape[:1] != features.shape[:1] \
                or occupancy.shape[1] != 1 or occupancy.shape[-2:] != features.shape[-2:]:
            raise ValueError('occupancy must have shape (B, 1, H, W)')
        if self.training and self.use_checkpoint:
            return checkpoint(
                self._forward_impl,
                features,
                occupancy,
                use_reentrant=False)
        return self._forward_impl(features, occupancy)

    def _forward_impl(self, features: Tensor, occupancy: Tensor) -> Tensor:
        height, width = features.shape[-2:]
        x = self.input_projection(features)
        mask = occupancy.to(dtype=x.dtype)
        pad_h = (-height) % (2**self.levels[0])
        pad_w = (-width) % (2**self.levels[1])
        if pad_w:
            x = _append_circular_width(x, pad_w)
            mask = _append_circular_width(mask, pad_w)
        if pad_h:
            x = _append_reflect_height(x, pad_h)
            mask = _append_reflect_height(mask, pad_h)

        records = []
        for level in range(max(self.levels)):
            use_h = level < self.levels[0]
            use_w = level < self.levels[1]
            if use_h and use_w:
                low, lh, hl, hh = _haar2d(x)
                next_mask = F.avg_pool2d(mask, 2, 2)
                details = self.detail_updates[level](torch.cat((lh, hl, hh), dim=1))
                details = details * next_mask
                records.append(('2d', details))
                x = low
            elif use_w:
                low, high = _haar_h(x)
                next_mask = 0.5 * (mask[..., 0::2] + mask[..., 1::2])
                records.append((
                    'h', self.detail_updates[level](high) * next_mask))
                x = low
            elif use_h:
                low, high = _haar_v(x)
                next_mask = 0.5 * (
                    mask[..., 0::2, :] + mask[..., 1::2, :])
                records.append((
                    'v', self.detail_updates[level](high) * next_mask))
                x = low
            mask = next_mask

        x = self.low_update(x) * mask
        for kind, detail in reversed(records):
            if kind == '2d':
                c = detail.shape[1] // 3
                x = _ihaar2d(x, detail[:, :c], detail[:, c:2*c], detail[:, 2*c:])
            elif kind == 'h':
                x = _ihaar_h(x, detail)
            else:
                x = _ihaar_v(x, detail)
        x = x[..., :height, :width]
        reconstructed = self.output_projection(x)
        branch = self.fusion(torch.cat((features, reconstructed), dim=1))
        delta = torch.tanh(self.residual_scale) * branch
        return features + delta * occupancy.to(dtype=delta.dtype)
