"""Fixed orthonormal two-dimensional Haar wavelet transforms."""

from typing import Tuple

import torch
from torch import Tensor, nn


class HaarDWT2D(nn.Module):
    """Split an image tensor into orthonormal Haar frequency bands.

    The returned band order is ``(LL, LH, HL, HH)``. ``LH`` applies the
    high-pass filter horizontally, while ``HL`` applies it vertically.
    Each output has shape ``(B, C, H / 2, W / 2)``.
    """

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        if x.ndim != 4:
            raise ValueError(
                f'HaarDWT2D expects a 4D (B, C, H, W) tensor, got {x.ndim}D')
        if x.shape[-2] % 2 != 0 or x.shape[-1] % 2 != 0:
            raise ValueError(
                'HaarDWT2D requires even spatial dimensions, '
                f'got H={x.shape[-2]} and W={x.shape[-1]}')

        x00 = x[..., 0::2, 0::2]
        x01 = x[..., 0::2, 1::2]
        x10 = x[..., 1::2, 0::2]
        x11 = x[..., 1::2, 1::2]

        ll = (x00 + x01 + x10 + x11) * 0.5
        lh = (x00 - x01 + x10 - x11) * 0.5
        hl = (x00 + x01 - x10 - x11) * 0.5
        hh = (x00 - x01 - x10 + x11) * 0.5
        return ll, lh, hl, hh


class HaarIDWT2D(nn.Module):
    """Reconstruct an image tensor from ``(LL, LH, HL, HH)`` bands."""

    def forward(
            self,
            ll: Tensor,
            lh: Tensor,
            hl: Tensor,
            hh: Tensor) -> Tensor:
        bands = (ll, lh, hl, hh)
        if any(band.ndim != 4 for band in bands):
            raise ValueError('HaarIDWT2D expects four 4D band tensors')
        if any(band.shape != ll.shape for band in bands[1:]):
            raise ValueError('HaarIDWT2D requires all bands to have one shape')
        if any(band.dtype != ll.dtype for band in bands[1:]):
            raise ValueError('HaarIDWT2D requires all bands to have one dtype')
        if any(band.device != ll.device for band in bands[1:]):
            raise ValueError('HaarIDWT2D requires all bands to share a device')

        x00 = (ll + lh + hl + hh) * 0.5
        x01 = (ll - lh + hl - hh) * 0.5
        x10 = (ll + lh - hl - hh) * 0.5
        x11 = (ll - lh - hl + hh) * 0.5

        batch, channels, height, width = ll.shape
        output = torch.empty(
            (batch, channels, height * 2, width * 2),
            dtype=ll.dtype,
            device=ll.device)
        output[..., 0::2, 0::2] = x00
        output[..., 0::2, 1::2] = x01
        output[..., 1::2, 0::2] = x10
        output[..., 1::2, 1::2] = x11
        return output
