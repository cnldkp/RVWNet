"""Residual block with fixed Haar bands and Mamba3 low-frequency context."""

from typing import Optional
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import (build_activation_layer, build_conv_layer,
                      build_norm_layer)
from mmengine.model import BaseModule
from mmdet3d.utils import ConfigType, OptConfigType, OptMultiConfig
from torch import Tensor

from .haar_wavelet import HaarDWT2D, HaarIDWT2D

# The repository vendors Mamba3 under ``third_party/mamba/`` rather than installing it in
# the RVWNet package. Add that directory only for this optional block.
_MAMBA_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..', '..', 'third_party', 'mamba'))
if _MAMBA_ROOT in sys.path:
    sys.path.remove(_MAMBA_ROOT)
sys.path.insert(0, _MAMBA_ROOT)

try:
    from mamba_ssm import Mamba3
    _MAMBA3_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - CUDA/Triton environment dependent
    # Importing Triton kernels can fail before model construction on CPU-only
    # hosts. Baseline RVWNet must remain importable; wavelet mode reports the
    # original exception in ``__init__`` below.
    Mamba3 = None
    _MAMBA3_IMPORT_ERROR = exc


def _run_mamba_fp32(low_mamba: nn.Module, low_norm: nn.Module,
                     sequence: Tensor) -> Tensor:
    """Run both scan directions in FP32, then restore the caller's dtype.

    Mamba3's fused scan is numerically sensitive to FP16 activations. Keeping
    this small path outside autocast avoids overflow while the surrounding
    convolutional block can continue to use AMP.
    """
    device_type = sequence.device.type
    with torch.autocast(device_type=device_type, enabled=False):
        sequence_fp32 = sequence.float()
        low_forward = low_mamba(sequence_fp32)
        low_reverse = torch.flip(
            low_mamba(torch.flip(sequence_fp32, dims=[1])), dims=[1])
        low = low_norm(0.5 * (low_forward + low_reverse))
    return low.to(dtype=sequence.dtype)


class WaveletMambaBlock(BaseModule):
    """Keep BasicBlock's three convolutions and add a wavelet branch."""

    def __init__(
            self,
            inplanes: int,
            planes: int,
            stride: int = 1,
            dilation: int = 1,
            downsample: Optional[nn.Module] = None,
            conv_cfg: OptConfigType = None,
            norm_cfg: ConfigType = dict(type='BN'),
            act_cfg: ConfigType = dict(type='LeakyReLU'),
            init_cfg: OptMultiConfig = None,
            wavelet_channels: Optional[int] = None,
            mamba3_cfg: Optional[dict] = None) -> None:
        super().__init__(init_cfg)
        self.wavelet_channels = int(wavelet_channels or planes)
        if self.wavelet_channels <= 0:
            raise ValueError('wavelet_channels must be positive')
        if Mamba3 is None:
            raise ImportError(
                'WaveletMambaBlock could not import Mamba3 from '
                f'{_MAMBA_ROOT}. Original error: '
                f'{type(_MAMBA3_IMPORT_ERROR).__name__}: '
                f'{_MAMBA3_IMPORT_ERROR}') from _MAMBA3_IMPORT_ERROR

        # The original three branches are intentionally kept unchanged.
        self.branch1 = nn.Sequential(
            build_conv_layer(conv_cfg, inplanes, planes, 3, stride=stride,
                             padding=1, bias=False),
            build_norm_layer(norm_cfg, planes)[1],
            build_activation_layer(act_cfg))
        self.branch2 = nn.Sequential(
            build_conv_layer(conv_cfg, inplanes, planes, 3, stride=stride,
                             padding=dilation * 2, dilation=2, bias=False),
            build_norm_layer(norm_cfg, planes)[1],
            build_activation_layer(act_cfg))
        self.branch3 = nn.Sequential(
            build_conv_layer(conv_cfg, inplanes, planes, 1, padding=0,
                             bias=False),
            build_norm_layer(norm_cfg, planes)[1],
            build_activation_layer(act_cfg),
            build_conv_layer(conv_cfg, planes, planes, 3, stride=stride,
                             padding=1, bias=False),
            build_norm_layer(norm_cfg, planes)[1],
            build_activation_layer(act_cfg))

        self.wavelet_input = nn.Sequential(
            build_conv_layer(conv_cfg, inplanes, self.wavelet_channels, 3,
                             stride=stride, padding=1, bias=False),
            build_norm_layer(norm_cfg, self.wavelet_channels)[1],
            build_activation_layer(act_cfg))
        self.dwt = HaarDWT2D()
        self.idwt = HaarIDWT2D()
        mamba_cfg = dict(mamba3_cfg or {})
        self.low_mamba = Mamba3(
            d_model=self.wavelet_channels,
            **mamba_cfg)
        self.low_norm = nn.LayerNorm(self.wavelet_channels)
        self.high_process = nn.Sequential(
            nn.Conv2d(self.wavelet_channels * 3, self.wavelet_channels * 3,
                      kernel_size=3, padding=1, groups=1, bias=False),
            build_norm_layer(norm_cfg, self.wavelet_channels * 3)[1],
            build_activation_layer(act_cfg))
        self.wavelet_output = nn.Sequential(
            nn.Conv2d(self.wavelet_channels, planes, kernel_size=1,
                      bias=False),
            build_norm_layer(norm_cfg, planes)[1],
            build_activation_layer(act_cfg))
        self.wavelet_scale = nn.Parameter(torch.tensor(0.0))

        self.fuse = nn.Sequential(
            build_conv_layer(conv_cfg, planes * 4, planes, 1, bias=False),
            build_norm_layer(norm_cfg, planes)[1])
        self.relu = build_activation_layer(act_cfg)
        self.downsample = downsample

    def forward(self, x: Tensor) -> Tensor:
        identity = x
        out1 = self.branch1(x)
        out2 = self.branch2(x)
        out3 = self.branch3(x)
        wavelet_out = self._wavelet_forward(x)
        out = self.fuse(torch.cat((out1, out2, out3, wavelet_out), dim=1))

        if self.downsample is not None:
            identity = self.downsample(x)
        out = out + identity
        return self.relu(out)

    def _wavelet_forward(self, x: Tensor) -> Tensor:
        projected = self.wavelet_input(x)
        height, width = projected.shape[-2:]
        padded = F.pad(projected, (0, width % 2, 0, height % 2))
        ll, lh, hl, hh = self.dwt(padded)

        sequence = ll.flatten(2).transpose(1, 2).contiguous()
        low = _run_mamba_fp32(self.low_mamba, self.low_norm, sequence)
        low = low.to(dtype=ll.dtype)
        low = low.transpose(1, 2).reshape_as(ll)

        high = self.high_process(torch.cat((lh, hl, hh), dim=1))
        # Mamba3/LayerNorm may promote the low-frequency path under AMP;
        # Haar IDWT requires all four bands to share one dtype.
        high = high.to(dtype=ll.dtype)
        high_bands = torch.chunk(high, 3, dim=1)
        # Keep the IDWT contract explicit under AMP/autocast.
        low = low.to(dtype=ll.dtype)
        high_bands = tuple(band.to(dtype=ll.dtype) for band in high_bands)
        reconstructed = self.idwt(low, *high_bands)
        reconstructed = reconstructed[..., :height, :width]
        branch = self.wavelet_output(reconstructed)
        return torch.tanh(self.wavelet_scale) * branch
