"""Projection statistics and reliability-guided wavelet band fusion."""

from numbers import Integral
from typing import Sequence, Tuple

import torch
import torch.nn.functional as F
import torch_scatter
from torch import Tensor, nn

from .haar_wavelet import HaarDWT2D, HaarIDWT2D


WaveletBands = Tuple[Tensor, Tensor, Tensor, Tensor]


class RangeWaveletFusion(nn.Module):
    """Memory-light wavelet refinement for a range-image feature map.

    Unlike :class:`WaveletReliabilityFusion`, this module has no point
    projection, dense point grid, reliability predictor, or cross-attention.
    It learns a per-channel scale for each Haar band and reconstructs a
    range-image residual.
    """

    def __init__(self, range_channels: int, wavelet_channels: int = 64) -> None:
        super().__init__()
        channel_values = (range_channels, wavelet_channels)
        if any(isinstance(value, bool)
               or not isinstance(value, Integral)
               or value <= 0 for value in channel_values):
            raise ValueError('channel counts must be positive integers')
        self.range_channels = int(range_channels)
        self.wavelet_channels = int(wavelet_channels)
        self.range_projection = nn.Conv2d(
            self.range_channels, self.wavelet_channels, kernel_size=1)
        self.dwt = HaarDWT2D()
        self.idwt = HaarIDWT2D()
        self.band_scale = nn.Parameter(
            torch.ones(4, self.wavelet_channels, 1, 1))
        self.range_output_projection = nn.Conv2d(
            self.wavelet_channels, self.range_channels, kernel_size=1)

    def forward(self, range_feats: Tensor) -> Tensor:
        if (range_feats.ndim != 4
                or range_feats.shape[1] != self.range_channels):
            raise ValueError(
                'range_feats must have shape '
                f'(B, {self.range_channels}, H, W)')
        height, width = range_feats.shape[-2:]
        padded = F.pad(range_feats, (0, width % 2, 0, height % 2))
        bands = self.dwt(self.range_projection(padded))
        scaled_bands = tuple(
            (band * self.band_scale[index]).to(dtype=bands[0].dtype)
            for index, band in enumerate(bands))
        reconstructed = self.range_output_projection(self.idwt(*scaled_bands))
        return reconstructed[..., :height, :width]


class ProjectionStatistics(nn.Module):
    """Build dense geometric statistics from an existing point projection."""

    def __init__(
            self,
            image_size: Tuple[int, int],
            validate_values: bool = False) -> None:
        super().__init__()
        if (not isinstance(image_size, (tuple, list))
                or len(image_size) != 2
                or any(isinstance(size, bool)
                       or not isinstance(size, Integral)
                       or size <= 0 for size in image_size)):
            raise ValueError('image_size must contain two positive integers')
        if not isinstance(validate_values, bool):
            raise ValueError('validate_values must be a boolean')
        self.image_size = tuple(int(size) for size in image_size)
        self.validate_values = validate_values

    def forward(
            self,
            voxel_coors: Tensor,
            inverse_map: Tensor,
            depth: Tensor,
            batch_size: int) -> Tensor:
        self._validate_inputs(voxel_coors, inverse_map, depth, batch_size)
        height, width = self.image_size
        depth = depth.reshape(-1)
        output = depth.new_zeros((batch_size, 5, height, width))
        if voxel_coors.shape[0] == 0:
            return output

        num_voxels = voxel_coors.shape[0]
        finite_depth = torch.nan_to_num(
            depth, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        count = torch.bincount(inverse_map, minlength=num_voxels).to(depth.dtype)
        depth_sum = depth.new_zeros(num_voxels).index_add(
            0, inverse_map, finite_depth)
        squared_sum = depth.new_zeros(num_voxels).index_add(
            0, inverse_map, finite_depth.square())
        mean = depth_sum / count.clamp_min(1.0)
        variance = squared_sum / count.clamp_min(1.0) - mean.square()
        positive_variance = variance > 0
        safe_variance = torch.where(
            positive_variance, variance, torch.ones_like(variance))
        std = safe_variance.sqrt() * positive_variance.to(variance.dtype)

        batch = voxel_coors[:, 0].long()
        row = voxel_coors[:, 1].long()
        column = voxel_coors[:, 2].long()
        flat_index = batch * (height * width) + row * width + column

        dense = depth.new_zeros((batch_size * height * width, 4))
        values = torch.stack((
            torch.ones_like(count),
            torch.log1p(count),
            torch.log1p(mean),
            torch.log1p(std),
        ), dim=1)
        dense = dense.index_copy(0, flat_index, values)
        dense = dense.view(batch_size, height, width, 4).permute(0, 3, 1, 2)

        valid = dense[:, 0].bool()
        discontinuity = self._local_discontinuity(dense[:, 2], valid)
        output = torch.cat((dense, discontinuity.unsqueeze(1)), dim=1)
        return torch.nan_to_num(output)

    def _validate_inputs(
            self,
            voxel_coors: Tensor,
            inverse_map: Tensor,
            depth: Tensor,
            batch_size: int) -> None:
        if voxel_coors.ndim != 2 or voxel_coors.shape[1] != 3:
            raise ValueError('voxel_coors must have shape (M, 3)')
        if inverse_map.ndim != 1:
            raise ValueError('inverse_map must be one-dimensional')
        if depth.ndim not in (1, 2) or (depth.ndim == 2 and depth.shape[1] != 1):
            raise ValueError('depth must have shape (N,) or (N, 1)')
        if depth.shape[0] != inverse_map.shape[0]:
            raise ValueError('depth and inverse_map must contain the same points')
        if not depth.is_floating_point():
            raise ValueError('depth must be floating point')
        if voxel_coors.dtype not in (torch.int32, torch.int64):
            raise ValueError('voxel_coors must have an integer dtype')
        if inverse_map.dtype not in (torch.int32, torch.int64):
            raise ValueError('inverse_map must have an integer dtype')
        if voxel_coors.device != inverse_map.device or depth.device != inverse_map.device:
            raise ValueError('projection inputs must share one device')
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError('batch_size must be a positive integer')
        if self.validate_values:
            if inverse_map.numel() > 0:
                if (inverse_map.min() < 0
                        or inverse_map.max() >= voxel_coors.shape[0]):
                    raise ValueError('inverse_map contains an invalid voxel index')
            if voxel_coors.numel() > 0:
                height, width = self.image_size
                if (voxel_coors[:, 0].min() < 0
                        or voxel_coors[:, 0].max() >= batch_size
                        or voxel_coors[:, 1].min() < 0
                        or voxel_coors[:, 1].max() >= height
                        or voxel_coors[:, 2].min() < 0
                        or voxel_coors[:, 2].max() >= width):
                    raise ValueError('voxel_coors are outside the dense image bounds')

    @staticmethod
    def _local_discontinuity(log_depth: Tensor, valid: Tensor) -> Tensor:
        horizontal_neighbors = (
            (torch.roll(log_depth, shifts=1, dims=-1),
             torch.roll(valid, shifts=1, dims=-1)),
            (torch.roll(log_depth, shifts=-1, dims=-1),
             torch.roll(valid, shifts=-1, dims=-1)),
        )
        up_depth = torch.zeros_like(log_depth)
        up_valid = torch.zeros_like(valid)
        up_depth[:, 1:] = log_depth[:, :-1]
        up_valid[:, 1:] = valid[:, :-1]
        down_depth = torch.zeros_like(log_depth)
        down_valid = torch.zeros_like(valid)
        down_depth[:, :-1] = log_depth[:, 1:]
        down_valid[:, :-1] = valid[:, 1:]

        discontinuities = []
        for neighbor_depth, neighbor_valid in (
                *horizontal_neighbors,
                (up_depth, up_valid),
                (down_depth, down_valid)):
            neighbor_pair = valid & neighbor_valid
            difference = (log_depth - neighbor_depth).abs()
            discontinuities.append(
                torch.where(neighbor_pair, difference, torch.zeros_like(difference)))
        return torch.stack(discontinuities, dim=0).amax(dim=0)


class _SharedReliabilityPredictor(nn.Module):
    """Predict range/point logits with circular horizontal context."""

    def __init__(self, hidden_channels: int) -> None:
        super().__init__()
        self.context = nn.Conv2d(8, hidden_channels, kernel_size=3, bias=True)
        self.activation = nn.ReLU(inplace=True)
        self.logits = nn.Conv2d(hidden_channels, 2, kernel_size=1, bias=True)
        nn.init.zeros_(self.logits.weight)
        nn.init.zeros_(self.logits.bias)

    def forward(self, x: Tensor) -> Tensor:
        x = F.pad(x, (1, 1, 0, 0), mode='circular')
        x = F.pad(x, (0, 0, 1, 1), mode='constant', value=0.0)
        return self.logits(self.activation(self.context(x)))


class ReliabilityGuidedBandFusion(nn.Module):
    """Fuse four range and point wavelet bands using source reliability."""

    def __init__(self, hidden_channels: int = 16, mode: str = 'learned') -> None:
        super().__init__()
        if mode not in ('learned', 'uniform'):
            raise ValueError("mode must be either 'learned' or 'uniform'")
        if hidden_channels <= 0:
            raise ValueError('hidden_channels must be positive')
        self.mode = mode
        self.predictor = (
            _SharedReliabilityPredictor(hidden_channels)
            if mode == 'learned' else None)

    def forward(
            self,
            range_bands: Sequence[Tensor],
            point_bands: Sequence[Tensor],
            stats: Tensor) -> Tuple[WaveletBands, Tensor]:
        band_shape = self._validate_inputs(range_bands, point_bands, stats)
        batch, _, height, width = band_shape
        downsampled_stats = F.adaptive_avg_pool2d(stats, (height, width))
        downsampled_stats = downsampled_stats.to(
            dtype=range_bands[0].dtype, device=range_bands[0].device)

        fused_bands = []
        band_weights = []
        for range_band, point_band in zip(range_bands, point_bands):
            if self.mode == 'uniform':
                weights = range_band.new_full((batch, 2, height, width), 0.5)
            else:
                range_energy = range_band.abs().mean(dim=1, keepdim=True)
                point_energy = point_band.abs().mean(dim=1, keepdim=True)
                predictor_input = torch.cat((
                    range_energy,
                    point_energy,
                    (range_energy - point_energy).abs(),
                    downsampled_stats,
                ), dim=1)
                weights = self.predictor(predictor_input).softmax(dim=1)

            fused = (
                weights[:, 0].unsqueeze(1) * range_band
                + weights[:, 1].unsqueeze(1) * point_band)
            fused_bands.append(fused)
            band_weights.append(weights)

        return tuple(fused_bands), torch.stack(band_weights, dim=1)

    @staticmethod
    def _validate_inputs(
            range_bands: Sequence[Tensor],
            point_bands: Sequence[Tensor],
            stats: Tensor) -> torch.Size:
        if len(range_bands) != 4 or len(point_bands) != 4:
            raise ValueError('range_bands and point_bands must each contain four tensors')
        all_bands = tuple(range_bands) + tuple(point_bands)
        if any(not isinstance(band, Tensor) or band.ndim != 4 for band in all_bands):
            raise ValueError('all bands must be four-dimensional tensors')
        if any(not band.is_floating_point() for band in all_bands):
            raise ValueError('all bands must be floating point')
        reference = range_bands[0]
        if any(band.shape != reference.shape for band in all_bands[1:]):
            raise ValueError('all range and point bands must have one shape')
        if any(band.dtype != reference.dtype for band in all_bands[1:]):
            raise ValueError('all range and point bands must have one dtype')
        if any(band.device != reference.device for band in all_bands[1:]):
            raise ValueError('all range and point bands must share one device')
        if stats.ndim != 4 or stats.shape[1] != 5:
            raise ValueError('stats must have five channels with shape (B, 5, H, W)')
        if not stats.is_floating_point():
            raise ValueError('stats must be floating point')
        if stats.shape[0] != reference.shape[0]:
            raise ValueError('stats and bands must have the same batch size')
        if stats.shape[-2:] != (reference.shape[-2] * 2, reference.shape[-1] * 2):
            raise ValueError('stats spatial shape must be twice the band shape')
        if stats.device != reference.device:
            raise ValueError('stats and bands must share one device')
        return reference.shape


class TwoTokenFrequencyCrossAttention(nn.Module):
    """Attend each point to one low- and one high-frequency token."""

    def __init__(
            self,
            point_channels: int,
            token_channels: int,
            out_channels: int,
            hidden_channels: int = 64,
            num_heads: int = 4) -> None:
        super().__init__()
        channel_values = (
            point_channels, token_channels, out_channels, hidden_channels)
        if any(isinstance(value, bool)
               or not isinstance(value, Integral)
               or value <= 0 for value in channel_values):
            raise ValueError('all channel counts must be positive integers')
        if (isinstance(num_heads, bool)
                or not isinstance(num_heads, Integral)
                or num_heads <= 0):
            raise ValueError('num_heads must be a positive integer')
        if hidden_channels % num_heads != 0:
            raise ValueError('hidden_channels must be divisible by num_heads')

        self.point_channels = int(point_channels)
        self.token_channels = int(token_channels)
        self.out_channels = int(out_channels)
        self.hidden_channels = int(hidden_channels)
        self.num_heads = int(num_heads)
        self.head_channels = self.hidden_channels // self.num_heads

        self.query_projection = nn.Linear(
            self.point_channels + 1, self.hidden_channels)
        self.key_projection = nn.Linear(
            self.token_channels, self.hidden_channels)
        self.value_projection = nn.Linear(
            self.token_channels, self.hidden_channels)
        self.output_projection = nn.Linear(
            self.hidden_channels, self.out_channels)

    def forward(
            self,
            point_feats: Tensor,
            low_tokens: Tensor,
            high_tokens: Tensor,
            depth: Tensor) -> Tuple[Tensor, Tensor]:
        self._validate_inputs(point_feats, low_tokens, high_tokens, depth)
        depth_dtype = (
            torch.float64 if depth.dtype == torch.float64 else torch.float32)
        safe_depth = torch.nan_to_num(
            depth.to(dtype=depth_dtype),
            nan=0.0,
            posinf=0.0,
            neginf=0.0).clamp_min(0.0)
        depth_encoding = torch.log1p(safe_depth).to(dtype=point_feats.dtype)
        query_input = torch.cat((point_feats, depth_encoding), dim=1)
        query = self.query_projection(query_input).view(
            -1, self.num_heads, self.head_channels)

        tokens = torch.stack((low_tokens, high_tokens), dim=1)
        keys = self.key_projection(tokens).view(
            -1, 2, self.num_heads, self.head_channels).permute(0, 2, 1, 3)
        values = self.value_projection(tokens).view(
            -1, 2, self.num_heads, self.head_channels).permute(0, 2, 1, 3)

        # scale = self.head_channels ** -0.5
        # scores = torch.einsum('nhd,nhtd->nht', query, keys) * scale
        # weights = scores.softmax(dim=-1)
        # attended = torch.einsum(
        #     'nht,nhtd->nhd', weights, values).reshape(
        #         -1, self.hidden_channels)
        # return self.output_projection(attended), weights
        scale = self.head_channels ** -0.5

        # 只将 Q·K 点积和 softmax 放到 FP32。
        # Q/K/V projection 和后续 value 聚合仍保持外层 AMP 精度。
        with torch.autocast(
                device_type=point_feats.device.type, enabled=False):
            scores = torch.einsum(
                'nhd,nhtd->nht',
                query.float(),
                keys.float()) * scale
            weights = scores.softmax(dim=-1)

        attended = torch.einsum(
            'nht,nhtd->nhd',
            weights.to(dtype=values.dtype),
            values).reshape(-1, self.hidden_channels)

        return self.output_projection(attended), weights

    def _validate_inputs(
            self,
            point_feats: Tensor,
            low_tokens: Tensor,
            high_tokens: Tensor,
            depth: Tensor) -> None:
        inputs = (point_feats, low_tokens, high_tokens, depth)
        if any(not isinstance(tensor, Tensor) for tensor in inputs):
            raise ValueError('all inputs must be tensors')
        if point_feats.ndim != 2 or point_feats.shape[1] != self.point_channels:
            raise ValueError(
                f'point_feats must have shape (N, {self.point_channels})')
        if (low_tokens.ndim != 2 or high_tokens.ndim != 2
                or low_tokens.shape[1] != self.token_channels
                or high_tokens.shape[1] != self.token_channels):
            raise ValueError(
                f'low and high tokens must have shape (N, {self.token_channels})')
        if depth.ndim != 2 or depth.shape[1] != 1:
            raise ValueError('depth must have shape (N, 1)')
        if any(tensor.shape[0] != point_feats.shape[0] for tensor in inputs[1:]):
            raise ValueError('all inputs must contain the same number of points')
        if any(not tensor.is_floating_point() for tensor in inputs):
            raise ValueError('all inputs must be floating point')
        if (low_tokens.dtype != point_feats.dtype
                or high_tokens.dtype != point_feats.dtype):
            raise ValueError(
                'point and frequency token inputs must share one dtype')
        if any(tensor.device != point_feats.device for tensor in inputs[1:]):
            raise ValueError('all inputs must share one device')


class WaveletReliabilityFusion(nn.Module):
    """Fuse range and projected point features in fixed Haar bands."""

    def __init__(
            self,
            range_channels: int,
            point_channels: int,
            point_output_channels: int,
            wavelet_channels: int = 64,
            reliability_hidden_channels: int = 16,
            num_heads: int = 4,
            reliability_mode: str = 'learned',
            use_cross_attention: bool = True,
            return_diagnostics: bool = False) -> None:
        super().__init__()
        channel_values = (
            range_channels, point_channels, point_output_channels,
            wavelet_channels, reliability_hidden_channels)
        if any(isinstance(value, bool)
               or not isinstance(value, Integral)
               or value <= 0 for value in channel_values):
            raise ValueError('all channel counts must be positive integers')
        if not isinstance(use_cross_attention, bool):
            raise ValueError('use_cross_attention must be a boolean')
        if not isinstance(return_diagnostics, bool):
            raise ValueError('return_diagnostics must be a boolean')

        self.range_channels = int(range_channels)
        self.point_channels = int(point_channels)
        self.point_output_channels = int(point_output_channels)
        self.wavelet_channels = int(wavelet_channels)
        self.num_heads = int(num_heads)
        self.use_cross_attention = use_cross_attention
        self.return_diagnostics = return_diagnostics

        self.range_projection = nn.Conv2d(
            self.range_channels, self.wavelet_channels, kernel_size=1)
        self.point_projection = nn.Linear(
            self.point_channels, self.wavelet_channels)
        self.dwt = HaarDWT2D()
        self.idwt = HaarIDWT2D()
        self.band_fusion = ReliabilityGuidedBandFusion(
            hidden_channels=reliability_hidden_channels,
            mode=reliability_mode)
        self.range_output_projection = nn.Conv2d(
            self.wavelet_channels, self.range_channels, kernel_size=1)
        if self.use_cross_attention:
            self.high_token_projection = nn.Conv2d(
                self.wavelet_channels * 3,
                self.wavelet_channels,
                kernel_size=1)
            self.cross_attention = TwoTokenFrequencyCrossAttention(
                point_channels=self.point_channels,
                token_channels=self.wavelet_channels,
                out_channels=self.point_output_channels,
                hidden_channels=self.wavelet_channels,
                num_heads=self.num_heads)
        else:
            self.high_token_projection = None
            self.cross_attention = None

    def forward(
            self,
            range_feats: Tensor,
            point_feats: Tensor,
            coors: Tensor,
            depth: Tensor,
            voxel_coors: Tensor,
            inverse_map: Tensor):
        self._validate_inputs(
            range_feats, point_feats, coors, depth, voxel_coors, inverse_map)
        batch_size, _, height, width = range_feats.shape

        range_grid = self.range_projection(range_feats)
        projected_points = self.point_projection(point_feats)
        point_grid = self._points_to_dense_grid(
            projected_points, voxel_coors, inverse_map,
            batch_size, height, width)

        range_bands = self.dwt(range_grid)
        point_bands = self.dwt(point_grid)
        statistics = ProjectionStatistics((height, width))(
            voxel_coors, inverse_map, depth, batch_size)
        fused_bands, source_weights = self.band_fusion(
            range_bands, point_bands, statistics)
        fused_bands_raw = fused_bands
        fused_bands = tuple(
            band.to(dtype=fused_bands_raw[0].dtype)
            for band in fused_bands_raw)
        range_delta = self.range_output_projection(self.idwt(*fused_bands))

        frequency_weights = None
        if self.cross_attention is None:
            point_delta = point_feats.new_zeros(
                (point_feats.shape[0], self.point_output_channels))
        else:
            low_grid = fused_bands[0]
            high_grid = self.high_token_projection(
                torch.cat(fused_bands[1:], dim=1))
            low_tokens = self._sample_point_tokens(
                low_grid, coors).to(dtype=point_feats.dtype)
            high_tokens = self._sample_point_tokens(
                high_grid, coors).to(dtype=point_feats.dtype)
            point_delta, frequency_weights = self.cross_attention(
                point_feats, low_tokens, high_tokens, depth)

        diagnostics = None
        if self.return_diagnostics:
            diagnostics = dict(
                source_weights=source_weights,
                frequency_weights=frequency_weights)
        return range_delta, point_delta, diagnostics

    @staticmethod
    def _points_to_dense_grid(
            point_feats: Tensor,
            voxel_coors: Tensor,
            inverse_map: Tensor,
            batch_size: int,
            height: int,
            width: int) -> Tensor:
        voxel_feats = torch_scatter.scatter_max(
            point_feats,
            inverse_map,
            dim=0,
            dim_size=voxel_coors.shape[0])[0]
        dense = point_feats.new_zeros(
            (batch_size, height, width, point_feats.shape[1]))
        dense[
            voxel_coors[:, 0],
            voxel_coors[:, 1],
            voxel_coors[:, 2],
        ] = voxel_feats
        return dense.permute(0, 3, 1, 2).contiguous()

    @staticmethod
    def _sample_point_tokens(token_grid: Tensor, coors: Tensor) -> Tensor:
        return token_grid[
            coors[:, 0],
            :,
            torch.div(coors[:, 1], 2, rounding_mode='floor'),
            torch.div(coors[:, 2], 2, rounding_mode='floor'),
        ]

    def _validate_inputs(
            self,
            range_feats: Tensor,
            point_feats: Tensor,
            coors: Tensor,
            depth: Tensor,
            voxel_coors: Tensor,
            inverse_map: Tensor) -> None:
        if (range_feats.ndim != 4
                or range_feats.shape[1] != self.range_channels):
            raise ValueError(
                'range_feats must have shape '
                f'(B, {self.range_channels}, H, W)')
        if (range_feats.shape[-2] % 2 != 0
                or range_feats.shape[-1] % 2 != 0):
            raise ValueError('range_feats must have even spatial dimensions')
        if (point_feats.ndim != 2
                or point_feats.shape[1] != self.point_channels):
            raise ValueError(
                f'point_feats must have shape (N, {self.point_channels})')
        if coors.ndim != 2 or coors.shape[1] != 3:
            raise ValueError('coors must have shape (N, 3)')
        if voxel_coors.ndim != 2 or voxel_coors.shape[1] != 3:
            raise ValueError('voxel_coors must have shape (M, 3)')
        if inverse_map.ndim != 1:
            raise ValueError('inverse_map must be one-dimensional')
        if depth.ndim != 2 or depth.shape[1] != 1:
            raise ValueError('depth must have shape (N, 1)')
        num_points = point_feats.shape[0]
        if (coors.shape[0] != num_points
                or depth.shape[0] != num_points
                or inverse_map.shape[0] != num_points):
            raise ValueError('all point inputs must contain the same number of points')
        if not range_feats.is_floating_point() or not point_feats.is_floating_point():
            raise ValueError('range_feats and point_feats must be floating point')
        if not depth.is_floating_point():
            raise ValueError('depth must be floating point')
        if coors.dtype not in (torch.int32, torch.int64):
            raise ValueError('coors must have an integer dtype')
        if voxel_coors.dtype not in (torch.int32, torch.int64):
            raise ValueError('voxel_coors must have an integer dtype')
        if inverse_map.dtype not in (torch.int32, torch.int64):
            raise ValueError('inverse_map must have an integer dtype')
        inputs = (point_feats, coors, depth, voxel_coors, inverse_map)
        if any(tensor.device != range_feats.device for tensor in inputs):
            raise ValueError('all inputs must share one device')
