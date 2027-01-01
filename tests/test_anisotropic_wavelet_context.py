import torch

from rvwnet.models.backbones.anisotropic_wavelet import (
    AnisotropicWaveletContext,
)


def test_anisotropic_wavelet_preserves_shape_and_empty_cells():
    module = AnisotropicWaveletContext(
        channels=8, wavelet_channels=4, levels=(2, 3)).eval()
    features = torch.randn(2, 8, 9, 17)
    occupancy = torch.ones(2, 1, 9, 17)
    occupancy[..., 0, 0] = 0

    output = module(features, occupancy)

    assert output.shape == features.shape
    assert torch.isfinite(output).all()
    torch.testing.assert_close(
        output[..., 0, 0], features[..., 0, 0], rtol=0, atol=0)


def test_anisotropic_wavelet_builds_requested_effective_window():
    module = AnisotropicWaveletContext(
        channels=8, wavelet_channels=4, levels=(3, 6))

    assert module.levels == (3, 6)
    assert module.effective_window == (8, 64)
    assert len(module.detail_updates) == 6


def test_anisotropic_wavelet_rejects_non_positive_levels():
    try:
        AnisotropicWaveletContext(
            channels=8, wavelet_channels=4, levels=(0, 3))
    except ValueError as exc:
        assert 'levels' in str(exc)
    else:
        raise AssertionError('non-positive levels must be rejected')


def test_anisotropic_wavelet_handles_window_larger_than_feature_map():
    module = AnisotropicWaveletContext(
        channels=4, wavelet_channels=4, levels=(4, 7)).eval()
    features = torch.randn(1, 4, 5, 9)
    occupancy = torch.ones(1, 1, 5, 9)

    output = module(features, occupancy)

    assert output.shape == features.shape
    assert torch.isfinite(output).all()


def test_anisotropic_wavelet_exposes_checkpoint_switch():
    module = AnisotropicWaveletContext(
        channels=4, wavelet_channels=4, levels=(1, 2),
        use_checkpoint=True)

    assert module.use_checkpoint is True
