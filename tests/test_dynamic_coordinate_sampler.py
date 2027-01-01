import importlib.util
from pathlib import Path

import torch


_PATH = Path(__file__).parents[1] / 'rvwnet/models/backbones/dynamic_coordinate_sampler.py'
_SPEC = importlib.util.spec_from_file_location('dynamic_coordinate_sampler', _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
DynamicCoordinateSampler = _MODULE.DynamicCoordinateSampler


def test_dynamic_sampler_preserves_target_shape_and_gradients():
    sampler = DynamicCoordinateSampler(8, max_offset=1.5)
    features = torch.randn(2, 8, 3, 5, requires_grad=True)

    output = sampler(features, (7, 11))

    assert output.shape == (2, 8, 7, 11)
    assert torch.isfinite(output).all()
    output.square().mean().backward()
    assert features.grad is not None
    assert torch.isfinite(features.grad).all()


def test_dynamic_sampler_zero_offset_is_regular_bilinear_sampling():
    sampler = DynamicCoordinateSampler(2, max_offset=2.0)
    features = torch.randn(1, 2, 3, 5)
    with torch.no_grad():
        sampler.offset[-1].weight.zero_()
        sampler.offset[-1].bias.zero_()

    actual = sampler(features, (6, 10))
    expected = torch.nn.functional.interpolate(
        features, size=(6, 10), mode='bilinear', align_corners=False)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)


def test_dynamic_sampler_rejects_invalid_target_size():
    sampler = DynamicCoordinateSampler(4)
    features = torch.randn(1, 4, 3, 5)

    try:
        sampler(features, (0, 5))
    except ValueError as exc:
        assert 'target_size' in str(exc)
    else:
        raise AssertionError('invalid target size must be rejected')
