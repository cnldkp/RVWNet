import pytest
import torch

from rvwnet.models.backbones.haar_wavelet import HaarDWT2D, HaarIDWT2D


def test_dwt_uses_declared_band_orientation():
    """LH is horizontal detail; HL is vertical detail."""
    x = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])

    ll, lh, hl, hh = HaarDWT2D()(x)

    torch.testing.assert_close(ll, torch.tensor([[[[5.0]]]]))
    torch.testing.assert_close(lh, torch.tensor([[[[-1.0]]]]))
    torch.testing.assert_close(hl, torch.tensor([[[[-2.0]]]]))
    torch.testing.assert_close(hh, torch.tensor([[[[0.0]]]]))


def test_idwt_reconstructs_input_and_shape():
    torch.manual_seed(7)
    x = torch.randn(2, 3, 8, 10, dtype=torch.float32)
    dwt = HaarDWT2D()
    idwt = HaarIDWT2D()

    reconstructed = idwt(*dwt(x))

    assert reconstructed.shape == x.shape
    torch.testing.assert_close(reconstructed, x, atol=1e-6, rtol=1e-6)


def test_dwt_and_idwt_have_finite_gradients():
    torch.manual_seed(11)
    x = torch.randn(2, 3, 6, 8, requires_grad=True)

    reconstructed = HaarIDWT2D()(*HaarDWT2D()(x))
    reconstructed.square().mean().backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize('shape', [(1, 2, 5, 8), (1, 2, 6, 7)])
def test_dwt_rejects_odd_spatial_dimensions(shape):
    with pytest.raises(ValueError, match='even'):
        HaarDWT2D()(torch.randn(shape))


def test_horizontal_two_pixel_roll_shifts_each_band_one_cell():
    torch.manual_seed(13)
    x = torch.randn(2, 3, 8, 10)
    dwt = HaarDWT2D()

    bands = dwt(x)
    shifted_bands = dwt(torch.roll(x, shifts=2, dims=-1))

    for band, shifted_band in zip(bands, shifted_bands):
        expected = torch.roll(band, shifts=1, dims=-1)
        torch.testing.assert_close(shifted_band, expected)
