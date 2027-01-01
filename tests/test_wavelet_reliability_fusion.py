import pytest
import torch

from rvwnet.models.backbones.wavelet_reliability_fusion import (
    ProjectionStatistics,
    ReliabilityGuidedBandFusion,
    TwoTokenFrequencyCrossAttention,
)


def test_projection_statistics_value_validation_is_opt_in():
    statistics = ProjectionStatistics(image_size=(2, 4))

    assert statistics.validate_values is False


@pytest.mark.parametrize(
    ('voxel_coors', 'inverse_map', 'match'),
    [
        (torch.tensor([[0, 0, 0]]), torch.tensor([1]), 'inverse_map'),
        (torch.tensor([[0, 2, 0]]), torch.tensor([0]), 'bounds'),
    ])
def test_projection_statistics_debug_validation_rejects_invalid_values(
        voxel_coors, inverse_map, match):
    statistics = ProjectionStatistics(
        image_size=(2, 4), validate_values=True)

    with pytest.raises(ValueError, match=match):
        statistics(
            voxel_coors,
            inverse_map,
            torch.tensor([1.0]),
            batch_size=1)


@pytest.mark.parametrize(
    'image_size',
    [
        (True, 4),
        (2.5, 4),
        (0, 4),
        (-1, 4),
    ])
def test_projection_statistics_rejects_non_positive_integer_image_size(
        image_size):
    with pytest.raises(ValueError, match='positive integers'):
        ProjectionStatistics(image_size=image_size)


def test_projection_statistics_known_cells_and_circular_horizontal_context():
    statistics = ProjectionStatistics(image_size=(2, 4))
    voxel_coors = torch.tensor([
        [0, 0, 0],
        [0, 0, 3],
        [0, 1, 0],
    ])
    inverse_map = torch.tensor([0, 0, 1, 2])
    depth = torch.tensor([[1.0], [3.0], [7.0], [1.0]])

    stats = statistics(
        voxel_coors, inverse_map, depth, batch_size=1)

    assert stats.shape == (1, 5, 2, 4)
    torch.testing.assert_close(stats[0, 0, 0, 0], torch.tensor(1.0))
    torch.testing.assert_close(stats[0, 1, 0, 0], torch.log1p(torch.tensor(2.0)))
    torch.testing.assert_close(stats[0, 2, 0, 0], torch.log1p(torch.tensor(2.0)))
    torch.testing.assert_close(stats[0, 3, 0, 0], torch.log1p(torch.tensor(1.0)))
    torch.testing.assert_close(stats[0, 3, 0, 3], torch.tensor(0.0))

    # Column 3 is a circular horizontal neighbor of column 0. Its depth is 7,
    # so the log-depth edge response at (0, 0) must include that difference.
    expected_wrap_edge = torch.log1p(torch.tensor(7.0)) - torch.log1p(torch.tensor(2.0))
    torch.testing.assert_close(stats[0, 4, 0, 0], expected_wrap_edge)

    # Rows 0 and 1 are regular vertical neighbors. There is no wrap from the
    # bottom row back to the top beyond this single in-bounds relation.
    torch.testing.assert_close(
        stats[0, 4, 1, 0],
        torch.log1p(torch.tensor(2.0)) - torch.log1p(torch.tensor(1.0)))


def test_projection_statistics_empty_image_is_finite():
    statistics = ProjectionStatistics(image_size=(2, 4))

    stats = statistics(
        torch.empty((0, 3), dtype=torch.long),
        torch.empty((0,), dtype=torch.long),
        torch.empty((0, 1)),
        batch_size=2)

    assert stats.shape == (2, 5, 2, 4)
    assert torch.count_nonzero(stats) == 0
    assert torch.isfinite(stats).all()


def test_projection_statistics_has_finite_depth_gradients():
    statistics = ProjectionStatistics(image_size=(2, 4))
    voxel_coors = torch.tensor([
        [0, 0, 0],
        [0, 0, 3],
        [0, 1, 0],
    ])
    inverse_map = torch.tensor([0, 0, 1, 2])
    depth = torch.tensor(
        [1.0, 3.0, 7.0, 1.0], requires_grad=True)

    stats = statistics(voxel_coors, inverse_map, depth, batch_size=1)
    stats.sum().backward()

    assert depth.grad is not None
    assert torch.isfinite(depth.grad).all()


def _make_bands(*, requires_grad=False):
    torch.manual_seed(21)
    range_bands = tuple(
        torch.randn(2, 3, 2, 4, requires_grad=requires_grad)
        for _ in range(4))
    point_bands = tuple(
        torch.randn(2, 3, 2, 4, requires_grad=requires_grad)
        for _ in range(4))
    return range_bands, point_bands


def test_learned_fusion_initializes_to_equal_source_weights():
    range_bands, point_bands = _make_bands()
    stats = torch.randn(2, 5, 4, 8)
    fusion = ReliabilityGuidedBandFusion(hidden_channels=8, mode='learned')

    fused, weights = fusion(range_bands, point_bands, stats)

    assert len(fused) == 4
    assert all(band.shape == range_bands[0].shape for band in fused)
    assert weights.shape == (2, 4, 2, 2, 4)
    torch.testing.assert_close(
        weights.sum(dim=2), torch.ones_like(weights[:, :, 0]))
    torch.testing.assert_close(weights, torch.full_like(weights, 0.5))
    for output, range_band, point_band in zip(
            fused, range_bands, point_bands):
        torch.testing.assert_close(output, (range_band + point_band) * 0.5)


def test_uniform_fusion_is_exact_arithmetic_mean():
    range_bands, point_bands = _make_bands()
    stats = torch.randn(2, 5, 4, 8)
    fusion = ReliabilityGuidedBandFusion(mode='uniform')

    fused, weights = fusion(range_bands, point_bands, stats)

    torch.testing.assert_close(weights, torch.full_like(weights, 0.5))
    for output, range_band, point_band in zip(
            fused, range_bands, point_bands):
        torch.testing.assert_close(output, (range_band + point_band) * 0.5)


def test_learned_fusion_has_finite_backward_gradients():
    range_bands, point_bands = _make_bands(requires_grad=True)
    stats = torch.randn(2, 5, 4, 8, requires_grad=True)
    fusion = ReliabilityGuidedBandFusion(hidden_channels=8, mode='learned')

    fused, weights = fusion(range_bands, point_bands, stats)
    loss = sum(output.square().mean() for output in fused) + weights.square().mean()
    loss.backward()

    for tensor in (*range_bands, *point_bands, stats):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()
    for parameter in fusion.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize(
    ('range_bands', 'point_bands', 'stats', 'match'),
    [
        ((torch.randn(1, 2, 2, 2),) * 3,
         (torch.randn(1, 2, 2, 2),) * 4,
         torch.randn(1, 5, 4, 4), 'four'),
        ((torch.randn(1, 2, 2, 2),) * 4,
         (torch.randn(1, 2, 2, 3),) * 4,
         torch.randn(1, 5, 4, 4), 'shape'),
        ((torch.ones(1, 2, 2, 2, dtype=torch.long),) * 4,
         (torch.randn(1, 2, 2, 2),) * 4,
         torch.randn(1, 5, 4, 4), 'floating'),
        ((torch.randn(1, 2, 2, 2),) * 4,
         (torch.randn(1, 2, 2, 2),) * 4,
         torch.randn(1, 4, 4, 4), 'five'),
    ])
def test_fusion_rejects_malformed_inputs(
        range_bands, point_bands, stats, match):
    fusion = ReliabilityGuidedBandFusion(mode='uniform')

    with pytest.raises(ValueError, match=match):
        fusion(range_bands, point_bands, stats)


def test_projection_statistics_rejects_vertical_wrap():
    statistics = ProjectionStatistics(image_size=(3, 2))
    voxel_coors = torch.tensor([[0, 0, 0], [0, 2, 0]])
    inverse_map = torch.tensor([0, 1])
    depth = torch.tensor([1.0, 9.0])

    stats = statistics(voxel_coors, inverse_map, depth, batch_size=1)

    torch.testing.assert_close(stats[0, 4], torch.zeros_like(stats[0, 4]))


def _make_attention_inputs(*, requires_grad=False):
    torch.manual_seed(37)
    return (
        torch.randn(6, 5, requires_grad=requires_grad),
        torch.randn(6, 3, requires_grad=requires_grad),
        torch.randn(6, 3, requires_grad=requires_grad),
        torch.rand(6, 1, requires_grad=requires_grad),
    )


def test_two_token_attention_outputs_normalized_finite_weights():
    point_feats, low_tokens, high_tokens, depth = _make_attention_inputs()
    attention = TwoTokenFrequencyCrossAttention(
        point_channels=5,
        token_channels=3,
        out_channels=7,
        hidden_channels=8,
        num_heads=4)

    residual, weights = attention(
        point_feats, low_tokens, high_tokens, depth)

    assert residual.shape == (6, 7)
    assert weights.shape == (6, 4, 2)
    torch.testing.assert_close(
        weights.sum(dim=-1), torch.ones_like(weights[..., 0]))
    assert torch.isfinite(residual).all()
    assert torch.isfinite(weights).all()


def test_two_token_attention_has_finite_backward_gradients():
    inputs = _make_attention_inputs(requires_grad=True)
    attention = TwoTokenFrequencyCrossAttention(
        point_channels=5,
        token_channels=3,
        out_channels=7,
        hidden_channels=8,
        num_heads=4)

    residual, weights = attention(*inputs)
    (residual.square().mean() + weights.square().mean()).backward()

    for tensor in inputs:
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()
    for parameter in attention.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_two_token_attention_is_point_permutation_equivariant():
    inputs = _make_attention_inputs()
    attention = TwoTokenFrequencyCrossAttention(
        point_channels=5,
        token_channels=3,
        out_channels=7,
        hidden_channels=8,
        num_heads=4)
    permutation = torch.tensor([2, 5, 0, 3, 1, 4])

    residual, weights = attention(*inputs)
    permuted_residual, permuted_weights = attention(
        *(tensor[permutation] for tensor in inputs))

    torch.testing.assert_close(permuted_residual, residual[permutation])
    torch.testing.assert_close(permuted_weights, weights[permutation])


def test_two_token_attention_handles_empty_point_batch():
    attention = TwoTokenFrequencyCrossAttention(
        point_channels=5,
        token_channels=3,
        out_channels=7,
        hidden_channels=8,
        num_heads=4)

    residual, weights = attention(
        torch.empty(0, 5),
        torch.empty(0, 3),
        torch.empty(0, 3),
        torch.empty(0, 1))

    assert residual.shape == (0, 7)
    assert weights.shape == (0, 4, 2)


def test_two_token_attention_sanitizes_nonfinite_and_negative_depth():
    point_feats, low_tokens, high_tokens, _ = _make_attention_inputs()
    depth = torch.tensor([
        [float('nan')], [float('inf')], [-float('inf')],
        [-5.0], [0.0], [100.0]])
    sanitized_depth = torch.tensor([[0.0], [0.0], [0.0], [0.0], [0.0], [100.0]])
    attention = TwoTokenFrequencyCrossAttention(
        point_channels=5,
        token_channels=3,
        out_channels=7,
        hidden_channels=8,
        num_heads=4)

    residual, weights = attention(
        point_feats, low_tokens, high_tokens, depth)
    expected_residual, expected_weights = attention(
        point_feats, low_tokens, high_tokens, sanitized_depth)

    assert torch.isfinite(residual).all()
    assert torch.isfinite(weights).all()
    torch.testing.assert_close(residual, expected_residual)
    torch.testing.assert_close(weights, expected_weights)


def test_two_token_attention_accepts_mixed_floating_depth_dtype():
    point_feats, low_tokens, high_tokens, _ = _make_attention_inputs(
        requires_grad=True)
    depth = torch.rand(6, 1, dtype=torch.float64, requires_grad=True)
    attention = TwoTokenFrequencyCrossAttention(
        point_channels=5,
        token_channels=3,
        out_channels=7,
        hidden_channels=8,
        num_heads=4)

    residual, weights = attention(
        point_feats, low_tokens, high_tokens, depth)
    (residual.square().mean() + weights.square().mean()).backward()

    assert torch.isfinite(residual).all()
    assert torch.isfinite(weights).all()
    for tensor in (point_feats, low_tokens, high_tokens, depth):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()
    for parameter in attention.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_two_token_attention_supports_cuda_autocast_with_fp32_depth():
    torch.manual_seed(41)
    point_feats = torch.randn(
        6, 5, device='cuda', dtype=torch.float16, requires_grad=True)
    low_tokens = torch.randn(
        6, 3, device='cuda', dtype=torch.float16, requires_grad=True)
    high_tokens = torch.randn(
        6, 3, device='cuda', dtype=torch.float16, requires_grad=True)
    coordinates = torch.randn(
        6, 3, device='cuda', dtype=torch.float32, requires_grad=True)
    depth = torch.linalg.vector_norm(
        coordinates, dim=1, keepdim=True)
    attention = TwoTokenFrequencyCrossAttention(
        point_channels=5,
        token_channels=3,
        out_channels=7,
        hidden_channels=8,
        num_heads=4).cuda()

    with torch.autocast(device_type='cuda', dtype=torch.float16):
        residual, weights = attention(
            point_feats, low_tokens, high_tokens, depth)
        loss = residual.float().square().mean() + weights.float().square().mean()
    loss.backward()

    assert residual.shape == (6, 7)
    assert weights.shape == (6, 4, 2)
    assert torch.isfinite(residual).all()
    assert torch.isfinite(weights).all()
    for tensor in (point_feats, low_tokens, high_tokens, coordinates):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()
    for parameter in attention.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize(
    ('point_feats', 'low_tokens', 'high_tokens', 'depth', 'match'),
    [
        (torch.randn(5, 5), torch.randn(6, 3), torch.randn(6, 3),
         torch.rand(6, 1), 'same number'),
        (torch.randn(6, 4), torch.randn(6, 3), torch.randn(6, 3),
         torch.rand(6, 1), 'point_feats'),
        (torch.randn(6, 5), torch.randn(6, 2), torch.randn(6, 3),
         torch.rand(6, 1), 'token'),
        (torch.randn(6, 5), torch.randn(6, 3), torch.randn(6, 3),
         torch.rand(6), 'depth'),
        (torch.ones(6, 5, dtype=torch.long), torch.randn(6, 3),
         torch.randn(6, 3), torch.rand(6, 1), 'floating'),
        (torch.randn(6, 5), torch.randn(6, 3, dtype=torch.float64),
         torch.randn(6, 3), torch.rand(6, 1), 'dtype'),
    ])
def test_two_token_attention_rejects_malformed_inputs(
        point_feats, low_tokens, high_tokens, depth, match):
    attention = TwoTokenFrequencyCrossAttention(
        point_channels=5,
        token_channels=3,
        out_channels=7,
        hidden_channels=8,
        num_heads=4)

    with pytest.raises(ValueError, match=match):
        attention(point_feats, low_tokens, high_tokens, depth)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_two_token_attention_rejects_device_mismatch():
    point_feats, low_tokens, high_tokens, depth = _make_attention_inputs()
    attention = TwoTokenFrequencyCrossAttention(
        point_channels=5,
        token_channels=3,
        out_channels=7,
        hidden_channels=8,
        num_heads=4)

    with pytest.raises(ValueError, match='device'):
        attention(point_feats.cuda(), low_tokens, high_tokens, depth)


@pytest.mark.parametrize(
    ('kwargs', 'match'),
    [
        (dict(point_channels=0, token_channels=3, out_channels=7), 'positive'),
        (dict(point_channels=5, token_channels=3, out_channels=7,
              hidden_channels=10, num_heads=4), 'divisible'),
        (dict(point_channels=5, token_channels=3, out_channels=7,
              hidden_channels=8, num_heads=0), 'positive'),
    ])
def test_two_token_attention_rejects_invalid_constructor_arguments(
        kwargs, match):
    with pytest.raises(ValueError, match=match):
        TwoTokenFrequencyCrossAttention(**kwargs)
