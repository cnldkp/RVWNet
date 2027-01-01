"""Optional bidirectional Mamba3 context for 2D feature maps."""

import os
import sys

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

_MAMBA_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..', '..', 'third_party', 'mamba'))
if _MAMBA_ROOT in sys.path:
    sys.path.remove(_MAMBA_ROOT)
sys.path.insert(0, _MAMBA_ROOT)

try:
    from mamba_ssm import Mamba3
    _MAMBA_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - runtime dependent
    Mamba3 = None
    _MAMBA_IMPORT_ERROR = exc


class SpatialMamba3(nn.Module):
    """Apply bidirectional Mamba3 scanning over flattened spatial positions."""

    def __init__(self, channels: int, mamba3_cfg=None,
                 use_checkpoint: bool = False) -> None:
        super().__init__()
        if channels <= 0:
            raise ValueError('channels must be positive')
        if Mamba3 is None:
            raise ImportError(
                'SpatialMamba3 could not import Mamba3: '
                f'{type(_MAMBA_IMPORT_ERROR).__name__}: {_MAMBA_IMPORT_ERROR}')
        self.channels = int(channels)
        self.use_checkpoint = bool(use_checkpoint)
        self.mamba = Mamba3(
            d_model=self.channels, **dict(mamba3_cfg or {}))
        self.norm = nn.LayerNorm(self.channels)

    def forward(self, features: Tensor) -> Tensor:
        if features.ndim != 4 or features.shape[1] != self.channels:
            raise ValueError(
                f'features must have shape (B, {self.channels}, H, W)')
        if self.training and self.use_checkpoint:
            return checkpoint(
                self._forward_impl, features, use_reentrant=False)
        return self._forward_impl(features)

    def _forward_impl(self, features: Tensor) -> Tensor:
        batch, _, height, width = features.shape
        sequence = features.flatten(2).transpose(1, 2).contiguous()
        device_type = features.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            sequence_fp32 = sequence.float()
            forward = self.mamba(sequence_fp32)
            reverse = torch.flip(
                self.mamba(torch.flip(sequence_fp32, dims=[1])), dims=[1])
            output = self.norm(0.5 * (forward + reverse))
        return output.to(features.dtype).transpose(1, 2).reshape(
            batch, self.channels, height, width)
