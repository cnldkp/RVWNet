import pytest

torch = pytest.importorskip('torch')

from rvwnet.models.backbones.spatial_mamba import (
    Mamba3, SpatialMamba3, _MAMBA_IMPORT_ERROR)


def test_spatial_mamba_rejects_invalid_channel_shape_before_kernel_call():
    if not torch.cuda.is_available():
        pytest.skip('SpatialMamba3 tests require CUDA')
    if Mamba3 is None:
        pytest.skip(f'Mamba3 unavailable: {_MAMBA_IMPORT_ERROR}')
    module = SpatialMamba3(
        8, dict(d_state=8, expand=2, headdim=8, chunk_size=8)).cuda()
    with pytest.raises(ValueError, match='features must have shape'):
        module(torch.randn(1, 7, 4, 8, device='cuda'))


@pytest.mark.skipif(
    Mamba3 is None or not torch.cuda.is_available(),
    reason='Mamba3 CUDA runtime unavailable')
def test_spatial_mamba_preserves_feature_map_shape():
    module = SpatialMamba3(
        8, dict(d_state=8, expand=2, headdim=8, chunk_size=8)).cuda()
    features = torch.randn(1, 8, 4, 8, device='cuda')
    assert module(features).shape == features.shape

