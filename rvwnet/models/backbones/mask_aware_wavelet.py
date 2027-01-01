"""Occupancy-aware Haar wavelet refinement for dense range features."""

from numbers import Integral

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .haar_wavelet import HaarDWT2D, HaarIDWT2D


class MaskAwareWaveletRefinement(nn.Module):
    """Return an occupied-cell-masked residual in the range-image domain.

    The input feature map is temporarily zero-padded when its spatial size is
    odd.  Occupancy is downsampled with average pooling to weight updates at
    the wavelet subband resolution.  Both frequency updates are disabled at
    initialization by zero-valued scalar parameters.
    """

    def __init__(self, range_channels: int, wavelet_channels: int = 64,
                 use_checkpoint: bool = False) -> None:
        super().__init__()
        channel_values = (range_channels, wavelet_channels)
        if any(isinstance(value, bool)
               or not isinstance(value, Integral)
               or value <= 0 for value in channel_values):
            raise ValueError('channel counts must be positive integers')

        self.range_channels = int(range_channels)
        self.wavelet_channels = int(wavelet_channels)
        self.use_checkpoint = bool(use_checkpoint)
        self.input_projection = nn.Conv2d(
            self.range_channels, self.wavelet_channels, kernel_size=1)
        self.dwt = HaarDWT2D()
        self.idwt = HaarIDWT2D()
        self.low_update = nn.Conv2d(
            self.wavelet_channels,
            self.wavelet_channels,
            kernel_size=3,
            padding=1)
        self.low_scale = nn.Parameter(torch.zeros(()))
        # Per-band/channel non-negative strength: this branch can only attenuate.
        self.high_scale = nn.Parameter(
            torch.zeros(3, self.wavelet_channels, 1, 1))
        self.output_projection = nn.Conv2d(
            self.wavelet_channels, self.range_channels, kernel_size=1)
        # Zero frequency updates must also produce a zero projected residual.
        # Keep the bias parameter so existing state_dict keys remain valid.
        nn.init.zeros_(self.output_projection.bias)

    def forward(self, range_feats: Tensor, occupancy: Tensor) -> Tensor:
        """Compute a residual for ``range_feats`` using ``occupancy``.

        ``occupancy`` may be boolean or floating point, but must have one
        channel and the same batch/spatial dimensions as ``range_feats``.
        Empty cells are guaranteed to remain exactly zero in the returned
        residual, including the padded/cropped odd-size path.
        """
        self._validate_inputs(range_feats, occupancy)
        if self.training and self.use_checkpoint:
            return checkpoint(
                self._forward_impl, range_feats, occupancy,
                use_reentrant=False)
        return self._forward_impl(range_feats, occupancy)

    def _forward_impl(self, range_feats: Tensor, occupancy: Tensor) -> Tensor:
        height, width = range_feats.shape[-2:]
        pad_height, pad_width = height % 2, width % 2
        padding = (0, pad_width, 0, pad_height)
        padded_features = F.pad(range_feats, padding)
        padded_occupancy = F.pad(
            occupancy.to(dtype=range_feats.dtype), padding)

        projected = self.input_projection(padded_features)
        original_bands = self.dwt(projected)
        ll, lh, hl, hh = original_bands
        occupancy_ratio = F.avg_pool2d(
            padded_occupancy, kernel_size=2, stride=2)

        low_delta = self.low_update(ll)
        refined_ll = (ll + self.low_scale * occupancy_ratio * low_delta).to(
            dtype=ll.dtype)

        high = torch.cat((lh, hl, hh), dim=1)
        suppression = self.high_scale.clamp(0.0, 1.0).reshape(
            1, self.wavelet_channels * 3, 1, 1)
        refined_high = (high * (1.0 - suppression * occupancy_ratio)).to(
            dtype=lh.dtype)
        refined_lh, refined_hl, refined_hh = torch.chunk(
            refined_high, chunks=3, dim=1)

        # Subtracting the unmodified reconstruction makes this module a true
        # residual path even though the projection layers have biases.
        original_reconstruction = self.idwt(*original_bands)
        refined_reconstruction = self.idwt(
            refined_ll, refined_lh, refined_hl, refined_hh)
        residual = self.output_projection(
            refined_reconstruction - original_reconstruction)
        residual = residual[..., :height, :width]
        return residual * occupancy.to(dtype=residual.dtype)

    def _validate_inputs(self, range_feats: Tensor, occupancy: Tensor) -> None:
        if not isinstance(range_feats, Tensor) or range_feats.ndim != 4:
            raise ValueError('range_feats must be a 4D tensor')
        if range_feats.shape[1] != self.range_channels:
            raise ValueError(
                f'range_feats must have {self.range_channels} channels')
        if not range_feats.is_floating_point():
            raise ValueError('range_feats must be floating point')
        if not isinstance(occupancy, Tensor) or occupancy.ndim != 4:
            raise ValueError('occupancy must be a 4D tensor')
        if occupancy.shape[0] != range_feats.shape[0]:
            raise ValueError('occupancy batch dimension must match range_feats')
        if occupancy.shape[1] != 1:
            raise ValueError('occupancy must have one channel')
        if occupancy.shape[-2:] != range_feats.shape[-2:]:
            raise ValueError('occupancy spatial shape must match range_feats')
        if not (occupancy.dtype == torch.bool or occupancy.is_floating_point()):
            raise ValueError('occupancy must be boolean or floating point')
        if occupancy.device != range_feats.device:
            raise ValueError('range_feats and occupancy must share one device')
