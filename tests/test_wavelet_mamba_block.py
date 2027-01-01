import pytest

torch = pytest.importorskip('torch')
nn = torch.nn

from rvwnet.models.backbones.wavelet_mamba_block import (
    Mamba3, WaveletMambaBlock, _MAMBA3_IMPORT_ERROR, _run_mamba_fp32)


def _cuda_or_skip():
    if not torch.cuda.is_available():
        pytest.skip('Mamba3 block tests require CUDA')
    if Mamba3 is None:
        pytest.skip(f'Mamba3 runtime unavailable: {_MAMBA3_IMPORT_ERROR}')


def _make_block(stride=1):
    _cuda_or_skip()
    return WaveletMambaBlock(
        inplanes=16,
        planes=16,
        stride=stride,
        dilation=1,
        wavelet_channels=16,
        mamba3_cfg=dict(d_state=8, expand=2, headdim=16, chunk_size=16),
    ).cuda().train()


def test_mamba_runner_disables_amp_and_restores_input_dtype():
    seen_dtypes = []

    class RecordingMamba(nn.Module):
        def forward(self, sequence):
            seen_dtypes.append(sequence.dtype)
            return sequence

    sequence = torch.randn(2, 8, 16, dtype=torch.float16)
    with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
        output = _run_mamba_fp32(
            RecordingMamba(), nn.LayerNorm(16), sequence)

    assert seen_dtypes == [torch.float32, torch.float32]
    assert output.dtype == sequence.dtype
    assert torch.isfinite(output).all()


@pytest.mark.parametrize('stride,shape,expected_hw', [
    (1, (2, 16, 8, 10), (8, 10)),
    (2, (2, 16, 9, 11), (5, 6)),
])
def test_wavelet_mamba_block_preserves_four_branch_output_shape(
        stride, shape, expected_hw):
    block = _make_block(stride)
    output = block(torch.randn(*shape, device='cuda'))
    assert output.shape == (shape[0], 16, *expected_hw)


def test_wavelet_mamba_block_backward_is_finite():
    block = _make_block()
    inputs = torch.randn(2, 16, 8, 10, device='cuda', requires_grad=True)
    loss = block(inputs).float().square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert inputs.grad is not None
    assert torch.isfinite(inputs.grad).all()
    assert block.wavelet_branch is not None


def test_wavelet_mamba_block_keeps_original_three_conv_branches():
    block = _make_block()
    assert all(hasattr(block, name) for name in ('branch1', 'branch2', 'branch3'))
    assert block.fuse[0].in_channels == 16 * 4
    assert isinstance(block.wavelet_branch, nn.Module)
