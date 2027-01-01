import pytest
import torch

from rvwnet.models.backbones.mask_aware_wavelet import (
    MaskAwareWaveletRefinement,
)


def test_refinement_is_zero_at_initialization_and_empty_cells():
    module = MaskAwareWaveletRefinement(range_channels=4, wavelet_channels=4)
    features = torch.randn(2, 4, 5, 7)
    occupancy = torch.zeros(2, 1, 5, 7)
    occupancy[:, :, 1:4, 2:6] = 1

    residual = module(features, occupancy)

    assert residual.shape == features.shape
    torch.testing.assert_close(residual, torch.zeros_like(residual))
    assert torch.count_nonzero(residual * (1 - occupancy)) == 0


def test_refinement_masks_empty_cells_after_nonzero_band_updates():
    module = MaskAwareWaveletRefinement(range_channels=2, wavelet_channels=2)
    features = torch.randn(1, 2, 5, 7)
    occupancy = torch.zeros(1, 1, 5, 7)
    occupancy[:, :, 1:4, 2:6] = 1

    with torch.no_grad():
        module.low_scale.fill_(1.0)
        module.high_scale.fill_(1.0)
        for parameter in module.low_update.parameters():
            parameter.fill_(0.25)

    residual = module(features, occupancy)

    assert torch.count_nonzero(residual * occupancy) > 0
    assert torch.count_nonzero(residual * (1 - occupancy)) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_refinement_keeps_idwt_bands_compatible_under_amp():
    module = MaskAwareWaveletRefinement(
        range_channels=4, wavelet_channels=4).cuda().train()
    with torch.no_grad():
        module.low_scale.fill_(1.0)
        module.high_scale.fill_(1.0)
    features = torch.randn(1, 4, 8, 10, device='cuda', requires_grad=True)
    occupancy = torch.ones(1, 1, 8, 10, device='cuda')
    with torch.autocast(device_type='cuda', dtype=torch.float16):
        residual = module(features, occupancy)
        loss = residual.float().square().mean()
    loss.backward()
    assert torch.isfinite(residual).all()
    assert features.grad is not None
    assert torch.isfinite(features.grad).all()


@pytest.mark.parametrize(
    ('features', 'occupancy', 'match'),
    [
        (torch.ones(1, 2, 4, 4, dtype=torch.long),
         torch.ones(1, 1, 4, 4), 'floating'),
        (torch.ones(1, 3, 4, 4),
         torch.ones(1, 1, 4, 4), 'channels'),
        (torch.ones(1, 2, 4, 4),
         torch.ones(1, 2, 4, 4), 'occupancy'),
        (torch.ones(1, 2, 4, 4),
         torch.ones(1, 1, 3, 4), 'spatial'),
    ],
)
def test_refinement_rejects_malformed_inputs(features, occupancy, match):
    module = MaskAwareWaveletRefinement(range_channels=2, wavelet_channels=2)

    with pytest.raises(ValueError, match=match):
        module(features, occupancy)
