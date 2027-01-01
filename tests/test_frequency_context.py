import pytest
import torch
from torch import nn


class RecordingMamba(nn.Module):
    calls = []
    varlen_calls = 0

    def __init__(self, d_model, **kwargs):
        super().__init__()
        self.d_model = d_model

    def forward(self, sequence, **kwargs):
        self.calls.append(tuple(sequence.shape))
        if 'cu_seqlens' in kwargs:
            type(self).varlen_calls += 1
        return sequence


def _module(monkeypatch):
    import rvwnet.models.backbones.frequency_context as frequency_context

    RecordingMamba.calls = []
    RecordingMamba.varlen_calls = 0
    monkeypatch.setattr(frequency_context, 'Mamba3', RecordingMamba)
    return frequency_context.OccupancyAwareFrequencyContext(
        channels=4,
        wavelet_channels=4,
        mamba3_cfg=dict(d_state=2, expand=2, headdim=2, chunk_size=2))


def test_frequency_context_preserves_shape_and_masks_empty_cells(monkeypatch):
    module = _module(monkeypatch).eval()
    features = torch.randn(2, 4, 5, 7)
    occupancy = torch.ones(2, 1, 5, 7)
    occupancy[..., 0, 0] = 0
    occupancy[..., -1, -1] = 0
    # Clear an entire aligned Haar block so downsampled validity has a hole.
    occupancy[..., 2:4, 2:4] = 0

    output = module(features, occupancy)

    assert output.shape == features.shape
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output[..., 0, 0], torch.zeros_like(output[..., 0, 0]))
    torch.testing.assert_close(output[..., -1, -1], torch.zeros_like(output[..., -1, -1]))
    assert torch.count_nonzero(output * (1 - occupancy)) == 0
    assert RecordingMamba.varlen_calls > 0


def test_frequency_context_scans_rows_and_columns_independently(monkeypatch):
    module = _module(monkeypatch).eval()
    features = torch.randn(1, 4, 4, 6)
    occupancy = torch.ones(1, 1, 4, 6)

    module(features, occupancy)

    # Three phase views, two directions per axis, each line remains a sequence.
    assert len(RecordingMamba.calls) == 12
    assert set(RecordingMamba.calls) == {(2, 3, 4), (3, 2, 4)}


def test_frequency_context_rejects_bad_occupancy(monkeypatch):
    module = _module(monkeypatch)
    with pytest.raises(ValueError, match='occupancy'):
        module(torch.randn(1, 4, 4, 6), torch.ones(1, 2, 4, 6))
