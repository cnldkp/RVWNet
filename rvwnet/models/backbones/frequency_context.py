"""Mask-aware multi-view Haar frequency context for range-image features."""

from typing import Optional, Sequence, Tuple
import os
import sys

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .haar_wavelet import HaarDWT2D, HaarIDWT2D

_MAMBA_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..', '..', 'third_party', 'mamba'))
if _MAMBA_ROOT in sys.path:
    sys.path.remove(_MAMBA_ROOT)
sys.path.insert(0, _MAMBA_ROOT)

try:
    from mamba_ssm import Mamba3
    _MAMBA_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - CUDA/Triton dependent
    Mamba3 = None
    _MAMBA_IMPORT_ERROR = exc


def _reflect_shift(x: Tensor, direction: int) -> Tensor:
    """Shift height by one cell with reflection instead of vertical wrapping."""
    height = x.shape[-2]
    if height <= 1:
        return x
    if direction > 0:
        padded = F.pad(x, (0, 0, 1, 0), mode='reflect')
        return padded[..., :height, :]
    aligned = torch.zeros_like(x)
    aligned[..., :-1, :] = x[..., 1:, :]
    return aligned


def _pad_for_dwt(x: Tensor, mask: Tensor) -> Tuple[Tensor, Tensor]:
    """Pad width circularly and height reflectively to even dimensions."""
    if x.shape[-1] % 2:
        x = torch.cat((x, x[..., :1]), dim=-1)
        mask = torch.cat((mask, mask[..., :1]), dim=-1)
    if x.shape[-2] % 2:
        if x.shape[-2] > 1:
            x = F.pad(x, (0, 0, 0, 1), mode='reflect')
            mask = F.pad(mask, (0, 0, 0, 1), mode='reflect')
        else:
            x = F.pad(x, (0, 0, 0, 1), mode='replicate')
            mask = F.pad(mask, (0, 0, 0, 1), mode='replicate')
    return x, mask


class OccupancyAwareFrequencyContext(nn.Module):
    """Apply multi-view Haar processing and masked axial Mamba residuals.

    The module returns a residual with the same shape as ``features``. Empty
    cells never receive a residual, and contiguous valid runs are independent
    Mamba sequences so holes cannot carry state between objects.
    """

    def __init__(self,
                 channels: int,
                 wavelet_channels: Optional[int] = None,
                 mamba3_cfg: Optional[dict] = None,
                 phase_views: Sequence[str] =
                 ('base', 'width_roll', 'height_reflect')) -> None:
        super().__init__()
        if channels <= 0:
            raise ValueError('channels must be positive')
        self.channels = int(channels)
        self.wavelet_channels = int(wavelet_channels or channels)
        valid_views = {'base', 'width_roll', 'height_reflect'}
        self.phase_views = tuple(phase_views)
        if not self.phase_views or any(v not in valid_views for v in self.phase_views):
            raise ValueError('phase_views contains an unsupported view')
        if Mamba3 is None:
            raise ImportError(
                'OccupancyAwareFrequencyContext could not import Mamba3: '
                f'{type(_MAMBA_IMPORT_ERROR).__name__}: {_MAMBA_IMPORT_ERROR}')

        self.input_projection = nn.Conv2d(
            self.channels, self.wavelet_channels, kernel_size=1, bias=False)
        self.dwt = HaarDWT2D()
        self.idwt = HaarIDWT2D()
        cfg = dict(mamba3_cfg or {})
        self.row_mamba = Mamba3(d_model=self.wavelet_channels, **cfg)
        self.col_mamba = Mamba3(d_model=self.wavelet_channels, **cfg)
        self.row_norm = nn.LayerNorm(self.wavelet_channels)
        self.col_norm = nn.LayerNorm(self.wavelet_channels)
        self.high_process = nn.Sequential(
            nn.Conv2d(self.wavelet_channels * 3,
                      self.wavelet_channels * 3, 3, padding=0, bias=False),
            nn.GELU())
        self.output_projection = nn.Conv2d(
            self.wavelet_channels, self.channels, kernel_size=1, bias=False)
        self.residual_scale = nn.Parameter(torch.zeros(()))

    def forward(self, features: Tensor, occupancy: Tensor) -> Tensor:
        self._validate(features, occupancy)
        occupancy = occupancy.to(dtype=features.dtype)
        original_shape = features.shape[-2:]
        projected = self.input_projection(features)
        residual = features.new_zeros(features.shape)
        reliability = features.new_zeros(
            (features.shape[0], 1, *original_shape))

        for view in self.phase_views:
            view_features, view_mask = self._make_view(projected, occupancy, view)
            padded_features, padded_mask = _pad_for_dwt(view_features, view_mask)
            ll, lh, hl, hh = self.dwt(padded_features)
            support = F.avg_pool2d(padded_mask, 2, 2)
            valid = F.max_pool2d(padded_mask, 2, 2) > 0

            low = self._axial_mamba(ll, valid) * support
            high_input = torch.cat((lh, hl, hh), dim=1)
            high_input = torch.cat(
                (high_input[..., -1:], high_input, high_input[..., :1]), dim=-1)
            if high_input.shape[-2] > 1:
                high_input = F.pad(high_input, (0, 0, 1, 1), mode='reflect')
            else:
                high_input = F.pad(high_input, (0, 0, 1, 1), mode='replicate')
            high = self.high_process(high_input)
            high = high * support.to(dtype=high.dtype) * valid.to(dtype=high.dtype)
            lh2, hl2, hh2 = torch.chunk(high, 3, dim=1)
            reconstructed = self.idwt(
                low.to(ll.dtype), lh2.to(ll.dtype), hl2.to(ll.dtype),
                hh2.to(ll.dtype))
            reconstructed = reconstructed[..., :projected.shape[-2],
                                           :projected.shape[-1]]
            delta = self.output_projection(reconstructed)
            delta, aligned_mask = self._undo_view(delta, view, view_mask)
            # Density attenuates partially occupied wavelet blocks.
            delta = delta * aligned_mask.to(delta.dtype)
            residual = residual + delta
            reliability = reliability + aligned_mask.to(reliability.dtype)

        residual = residual / reliability.clamp_min(1.0)
        residual = torch.tanh(self.residual_scale) * residual
        return residual * occupancy.to(dtype=residual.dtype)

    def _axial_mamba(self, low: Tensor, valid: Tensor) -> Tensor:
        row = self._scan_lines(low, valid, axis='row')
        col = self._scan_lines(low, valid, axis='col')
        return 0.5 * (row + col)

    def _scan_lines(self, low: Tensor, valid: Tensor, axis: str) -> Tensor:
        batch, channels, height, width = low.shape
        if axis == 'row':
            sequence = low.permute(0, 2, 3, 1).reshape(batch * height, width,
                                                        channels)
            mask = valid.permute(0, 2, 3, 1).reshape(batch * height, width)
            module, norm = self.row_mamba, self.row_norm
        else:
            sequence = low.permute(0, 3, 2, 1).reshape(batch * width, height,
                                                        channels)
            mask = valid.permute(0, 3, 2, 1).reshape(batch * width, height)
            module, norm = self.col_mamba, self.col_norm

        output = low.new_zeros(sequence.shape)
        full = mask.all(dim=1)
        if full.any():
            selected = sequence[full].float()
            with torch.autocast(device_type=low.device.type, enabled=False):
                forward = module(selected)
                reverse = torch.flip(module(torch.flip(selected, dims=[1])),
                                     dims=[1])
                output[full] = norm(0.5 * (forward + reverse)).to(output.dtype)

        specs = []
        for index in (~full).nonzero(as_tuple=False).flatten().tolist():
            positions = mask[index]
            start = 0
            while start < positions.numel():
                if not bool(positions[start]):
                    start += 1
                    continue
                end = start
                while end < positions.numel() and bool(positions[end]):
                    end += 1
                specs.append((index, start, end))
                start = end

        if specs:
            segments = [sequence[i:i + 1, start:end].float()
                        for i, start, end in specs]
            lengths = torch.tensor(
                [segment.shape[1] for segment in segments],
                dtype=torch.int32,
                device=low.device)
            cu_seqlens = F.pad(torch.cumsum(lengths, dim=0), (1, 0))
            packed = torch.cat(segments, dim=1)
            reverse_packed = torch.cat(
                [torch.flip(segment, dims=[1]) for segment in segments], dim=1)
            with torch.autocast(device_type=low.device.type, enabled=False):
                forward = module(packed, cu_seqlens=cu_seqlens)
                reverse = module(
                    reverse_packed, cu_seqlens=cu_seqlens)
            offset = 0
            for (index, start, end), length in zip(specs, lengths.tolist()):
                forward_segment = forward[:, offset:offset + length]
                reverse_segment = torch.flip(
                    reverse[:, offset:offset + length], dims=[1])
                value = norm(
                    0.5 * (forward_segment + reverse_segment)).to(output.dtype)
                output[index:index + 1, start:end] = value
                offset += length

        if axis == 'row':
            return output.reshape(batch, height, width, channels).permute(
                0, 3, 1, 2)
        return output.reshape(batch, width, height, channels).permute(
            0, 3, 2, 1)

    def _make_view(self, features: Tensor, mask: Tensor, view: str):
        if view == 'base':
            return features, mask
        if view == 'width_roll':
            return torch.roll(features, 1, dims=-1), torch.roll(mask, 1, dims=-1)
        return _reflect_shift(features, 1), _reflect_shift(mask, 1)

    def _undo_view(self, features: Tensor, view: str, mask: Tensor):
        if view == 'base':
            return features, mask
        if view == 'width_roll':
            return torch.roll(features, -1, dims=-1), torch.roll(mask, -1, dims=-1)
        return _reflect_shift(features, -1), _reflect_shift(mask, -1)

    def _validate(self, features: Tensor, occupancy: Tensor) -> None:
        if not isinstance(features, Tensor) or features.ndim != 4:
            raise ValueError('features must be a 4D tensor')
        if features.shape[1] != self.channels or not features.is_floating_point():
            raise ValueError('features has an invalid channel count or dtype')
        if (not isinstance(occupancy, Tensor) or occupancy.ndim != 4
                or occupancy.shape[0] != features.shape[0]
                or occupancy.shape[1] != 1
                or occupancy.shape[-2:] != features.shape[-2:]):
            raise ValueError('occupancy must have shape (B, 1, H, W)')
        if occupancy.device != features.device:
            raise ValueError('features and occupancy must share a device')
