from copy import deepcopy

import pytest
import torch
from mmengine.config import Config

from rvwnet.models.backbones import RVWNetBackbone
from rvwnet.models.backbones.rvwnet_backbone import BasicBlock
from rvwnet.models.backbones.wavelet_reliability_fusion import (
    RangeWaveletFusion,
    WaveletReliabilityFusion,
)
from rvwnet.models.backbones.dynamic_coordinate_sampler import (
    DynamicCoordinateSampler,
)


def _composite_inputs(device='cpu', dtype=torch.float32):
    torch.manual_seed(101)
    coors = torch.tensor([
        [0, 0, 0],
        [0, 0, 0],
        [0, 1, 2],
        [0, 3, 5],
        [1, 0, 1],
        [1, 2, 4],
    ], device=device, dtype=torch.long)
    voxel_coors = torch.tensor([
        [0, 0, 0],
        [0, 1, 2],
        [0, 3, 5],
        [1, 0, 1],
        [1, 2, 4],
    ], device=device, dtype=torch.long)
    inverse_map = torch.tensor(
        [0, 0, 1, 2, 3, 4], device=device, dtype=torch.long)
    return dict(
        range_feats=torch.randn(
            2, 6, 4, 6, device=device, dtype=dtype, requires_grad=True),
        point_feats=torch.randn(
            6, 5, device=device, dtype=dtype, requires_grad=True),
        coors=coors,
        depth=torch.rand(
            6, 1, device=device, dtype=torch.float32, requires_grad=True),
        voxel_coors=voxel_coors,
        inverse_map=inverse_map,
    )


def _composite(**kwargs):
    defaults = dict(
        range_channels=6,
        point_channels=5,
        point_output_channels=7,
        wavelet_channels=8,
        reliability_hidden_channels=4,
        num_heads=4,
        return_diagnostics=True,
    )
    defaults.update(kwargs)
    return WaveletReliabilityFusion(**defaults)


def test_wavelet_reliability_fusion_shapes_diagnostics_and_finite_backward():
    module = _composite()
    inputs = _composite_inputs()

    range_delta, point_delta, diagnostics = module(**inputs)

    assert range_delta.shape == (2, 6, 4, 6)
    assert point_delta.shape == (6, 7)
    assert diagnostics is not None
    assert diagnostics['source_weights'].shape == (2, 4, 2, 2, 3)
    assert diagnostics['frequency_weights'].shape == (6, 4, 2)
    assert torch.isfinite(range_delta).all()
    assert torch.isfinite(point_delta).all()
    assert torch.isfinite(diagnostics['source_weights']).all()
    assert torch.isfinite(diagnostics['frequency_weights']).all()

    loss = range_delta.square().mean() + point_delta.square().mean()
    loss.backward()
    for tensor in (inputs['range_feats'], inputs['point_feats'], inputs['depth']):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_uniform_no_attention_ablation_returns_exact_zero_point_delta():
    module = _composite(
        reliability_mode='uniform',
        use_cross_attention=False,
        return_diagnostics=True)

    inputs = _composite_inputs()
    range_delta, point_delta, diagnostics = module(**inputs)

    assert torch.isfinite(range_delta).all()
    assert module.high_token_projection is None
    assert module.cross_attention is None
    torch.testing.assert_close(
        point_delta, torch.zeros_like(point_delta), rtol=0, atol=0)
    assert diagnostics['frequency_weights'] is None
    torch.testing.assert_close(
        diagnostics['source_weights'],
        torch.full_like(diagnostics['source_weights'], 0.5))

    range_delta.square().mean().backward()
    for parameter in module.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    for tensor in (inputs['range_feats'], inputs['point_feats']):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_composite_reuses_supplied_mapping_without_torch_unique(monkeypatch):
    module = _composite(return_diagnostics=False)

    def fail_unique(*args, **kwargs):
        raise AssertionError('composite must reuse inverse_map')

    monkeypatch.setattr(torch, 'unique', fail_unique)
    range_delta, point_delta, diagnostics = module(**_composite_inputs())

    assert range_delta.shape == (2, 6, 4, 6)
    assert point_delta.shape == (6, 7)
    assert diagnostics is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_composite_supports_cuda_autocast_forward_and_backward():
    module = _composite(return_diagnostics=False).cuda()
    inputs = _composite_inputs(device='cuda', dtype=torch.float16)

    with torch.autocast(device_type='cuda', dtype=torch.float16):
        range_delta, point_delta, diagnostics = module(**inputs)
        loss = range_delta.float().square().mean() + point_delta.float().square().mean()
    loss.backward()

    assert diagnostics is None
    assert torch.isfinite(range_delta).all()
    assert torch.isfinite(point_delta).all()
    for tensor in (inputs['range_feats'], inputs['point_feats'], inputs['depth']):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def _backbone_kwargs(wavelet_cfg=None):
    kwargs = dict(
        in_channels=20,
        point_in_channels=384,
        output_shape=(8, 8),
        depth=11,
        stem_channels=128,
        num_stages=4,
        out_channels=(128, 128, 128, 128),
        strides=(1, 2, 2, 2),
        dilations=(1, 1, 1, 1),
        fuse_channels=(256, 128),
        norm_cfg=dict(type='BN'),
        point_norm_cfg=dict(type='BN1d'))
    if wavelet_cfg is not None:
        kwargs['wavelet_cfg'] = wavelet_cfg
    return kwargs


def _context_cfg(**overrides):
    context = dict(
        wavelet_refine=dict(enabled=False, wavelet_channels=8),
        mamba_after_wavelet=dict(enabled=False),
        mamba_after_res_layers=dict(enabled=False, stages=(3, 4)))
    context.update(overrides)
    return context


def _wavelet_cfg():
    return dict(
        wavelet_channels=8,
        mamba3_cfg=dict(d_state=8, expand=2, headdim=8, chunk_size=8))


def _backbone_input(include_mapping=True):
    torch.manual_seed(103)
    coors = torch.tensor([
        [0, 0, 0],
        [0, 0, 0],
        [0, 1, 2],
        [0, 3, 5],
        [0, 5, 1],
        [0, 7, 7],
    ], dtype=torch.long)
    voxel_coors = torch.tensor([
        [0, 0, 0],
        [0, 1, 2],
        [0, 3, 5],
        [0, 5, 1],
        [0, 7, 7],
    ], dtype=torch.long)
    voxel_dict = dict(
        point_feats=[torch.randn(6, 256)],
        voxel_feats=torch.randn(5, 20),
        voxel_coors=voxel_coors,
        coors=coors,
        depth=torch.rand(6, 1))
    if include_mapping:
        voxel_dict['inverse_map'] = torch.tensor([0, 0, 1, 2, 3, 4])
    return voxel_dict


def _training_backbone_input(device='cpu'):
    first = _backbone_input(include_mapping=True)
    second_coors = first['coors'].clone()
    second_coors[:, 0] = 1
    second_voxel_coors = first['voxel_coors'].clone()
    second_voxel_coors[:, 0] = 1
    torch.manual_seed(109)
    return dict(
        point_feats=[torch.cat((
            first['point_feats'][0], torch.randn(6, 256)), dim=0).to(device)],
        voxel_feats=torch.cat((
            first['voxel_feats'], torch.randn(5, 20)), dim=0).to(device),
        voxel_coors=torch.cat((
            first['voxel_coors'], second_voxel_coors), dim=0).to(device),
        coors=torch.cat((first['coors'], second_coors), dim=0).to(device),
        depth=torch.cat((
            first['depth'], torch.rand(6, 1)), dim=0).to(device),
        inverse_map=torch.cat((
            first['inverse_map'], first['inverse_map'] + 5), dim=0).to(device),
    )


def _assert_core_outputs_equal(actual, expected):
    assert len(actual['voxel_feats']) == len(expected['voxel_feats'])
    assert len(actual['point_feats_backbone']) == len(
        expected['point_feats_backbone'])
    for actual_output, expected_output in zip(
            actual['voxel_feats'], expected['voxel_feats']):
        torch.testing.assert_close(
            actual_output, expected_output, rtol=0, atol=0)
    for actual_output, expected_output in zip(
            actual['point_feats_backbone'], expected['point_feats_backbone']):
        torch.testing.assert_close(
            actual_output, expected_output, rtol=0, atol=0)


def test_backbone_without_wavelet_cfg_forwards_without_inverse_map():
    backbone = RVWNetBackbone(**_backbone_kwargs()).eval()

    with torch.no_grad():
        output = backbone(_backbone_input(include_mapping=False))

    assert output['voxel_feats'][0].shape == (1, 128, 8, 8)
    assert output['point_feats_backbone'][0].shape == (6, 128)
    assert 'wavelet_diagnostics' not in output


def test_empty_context_cfg_keeps_basicblock_baseline():
    backbone = RVWNetBackbone(**_backbone_kwargs(), context_cfg=dict())
    assert backbone.block is BasicBlock
    assert backbone.wavelet_refinement is None
    assert len(backbone.stage_mambas) == 0
    assert backbone.frequency_context_stem is None
    assert len(backbone.frequency_context_stages) == 0
    assert backbone.stem_mamba_context is None
    assert len(backbone.stage_anisotropic_wavelets) == 0


def test_dynamic_scale_fusion_switch_builds_samplers():
    backbone = RVWNetBackbone(
        **_backbone_kwargs(),
        context_cfg=dict(
            dynamic_scale_fusion=dict(enabled=True, max_offset=0.5)))

    assert len(backbone.dynamic_scale_samplers) == 4
    assert all(isinstance(module, DynamicCoordinateSampler)
               for module in backbone.dynamic_scale_samplers)


def test_dynamic_scale_fusion_disabled_keeps_nearest_path():
    backbone = RVWNetBackbone(
        **_backbone_kwargs(),
        context_cfg=dict(
            dynamic_scale_fusion=dict(enabled=False)))

    assert len(backbone.dynamic_scale_samplers) == 0


def test_frequency_context_can_be_disabled_without_building_modules():
    backbone = RVWNetBackbone(
        **_backbone_kwargs(),
        context_cfg=_context_cfg(
            frequency_context=dict(enabled=False)))
    assert backbone.frequency_context_stem is None
    assert len(backbone.frequency_context_stages) == 0


def test_frequency_context_selects_stem_and_individual_stages(monkeypatch):
    import rvwnet.models.backbones.frequency_context as frequency_context

    class FakeMamba(torch.nn.Module):
        def __init__(self, d_model, **kwargs):
            super().__init__()

        def forward(self, sequence, **kwargs):
            return sequence

    monkeypatch.setattr(frequency_context, 'Mamba3', FakeMamba)
    backbone = RVWNetBackbone(
        **_backbone_kwargs(),
        context_cfg=_context_cfg(
            frequency_context=dict(
                enabled=True,
                stem_enabled=False,
                stages=(2, 4),
                wavelet_channels=8,
                mamba3_cfg=dict(d_state=2, expand=2, headdim=2,
                                chunk_size=2))))
    assert backbone.frequency_context_stem is None
    assert set(backbone.frequency_context_stages.keys()) == {'2', '4'}


def test_frequency_context_stage_occupancy_scales_coordinates(monkeypatch):
    import rvwnet.models.backbones.frequency_context as frequency_context

    class FakeMamba(torch.nn.Module):
        def __init__(self, d_model, **kwargs):
            super().__init__()

        def forward(self, sequence, **kwargs):
            return sequence

    monkeypatch.setattr(frequency_context, 'Mamba3', FakeMamba)
    backbone = RVWNetBackbone(
        **_backbone_kwargs(),
        context_cfg=_context_cfg(
            frequency_context=dict(
                enabled=True,
                stem_enabled=False,
                stages=(2,),
                wavelet_channels=8,
                mamba3_cfg=dict(d_state=2, expand=2, headdim=2,
                                chunk_size=2)))).eval()

    captured = []
    original = backbone._occupancy_to_pixel

    def wrapped(coors, batch_size, stride=1):
        if stride == 2:
            captured.append(coors.detach().clone())
        return original(coors, batch_size, stride)

    backbone._occupancy_to_pixel = wrapped
    with torch.no_grad():
        backbone(_backbone_input(include_mapping=False))

    assert captured
    assert int(captured[0][:, 1].max()) < 4
    assert int(captured[0][:, 2].max()) < 4


def test_stage_anisotropic_wavelet_selects_requested_stages():
    backbone = RVWNetBackbone(
        **_backbone_kwargs(),
        context_cfg=_context_cfg(
            stage_anisotropic_wavelet=dict(
                enabled=True,
                stages=(2, 4),
                wavelet_channels=8,
                levels={2: (2, 3), 4: (3, 5)})))
    assert set(backbone.stage_anisotropic_wavelets.keys()) == {'2', '4'}
    assert backbone.stage_anisotropic_wavelets['4'].effective_window == (8, 32)


def test_wavelet_refinement_is_optional_and_keeps_basicblock():
    backbone = RVWNetBackbone(
        **_backbone_kwargs(),
        context_cfg=_context_cfg(
            wavelet_refine=dict(enabled=True, wavelet_channels=8)))
    assert backbone.block is BasicBlock
    assert backbone.wavelet_refinement is not None


def test_wavelet_occupancy_mode_defaults_to_real_mask():
    backbone = RVWNetBackbone(**_backbone_kwargs())
    sparse = torch.zeros(1, 1, 8, 8)
    sparse[..., 1, 2] = 1

    resolved = backbone._resolve_wavelet_occupancy(sparse)

    torch.testing.assert_close(resolved, sparse, rtol=0, atol=0)


def test_wavelet_occupancy_mode_all_one_uses_dense_mask():
    backbone = RVWNetBackbone(
        **_backbone_kwargs(),
        context_cfg=dict(occupancy_mode='all_one'))
    sparse = torch.zeros(1, 1, 8, 8)
    sparse[..., 1, 2] = 1

    resolved = backbone._resolve_wavelet_occupancy(sparse)

    torch.testing.assert_close(resolved, torch.ones_like(sparse), rtol=0, atol=0)


def test_wavelet_occupancy_mode_rejects_unknown_value():
    with pytest.raises(ValueError, match='occupancy_mode'):
        RVWNetBackbone(
            **_backbone_kwargs(),
            context_cfg=dict(occupancy_mode='random'))


def test_invalid_mamba_stage_index_is_rejected():
    with pytest.raises(ValueError, match='stage indices'):
        RVWNetBackbone(
            **_backbone_kwargs(),
            context_cfg=_context_cfg(
                mamba_after_res_layers=dict(enabled=True, stages=(5,))))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Mamba3 requires CUDA')
def test_enabled_backbone_does_not_require_projection_mapping_for_wavelet():
    backbone = RVWNetBackbone(
        **_backbone_kwargs(),
        context_cfg=_context_cfg(
            wavelet_refine=dict(enabled=True, wavelet_channels=8))).eval()
    output = backbone(_backbone_input(include_mapping=False))
    assert output['voxel_feats'][0].shape == (1, 128, 8, 8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Mamba3 requires CUDA')
def test_enabled_zero_gate_preserves_output_contract():
    torch.manual_seed(107)
    enabled = RVWNetBackbone(
        **_backbone_kwargs(),
        context_cfg=_context_cfg(
            wavelet_refine=dict(enabled=True, wavelet_channels=8))).eval()
    inputs = _backbone_input(include_mapping=True)

    with torch.no_grad():
        actual = enabled(deepcopy(inputs))
    assert actual['voxel_feats'][0].shape == (1, 128, 8, 8)
    assert actual['point_feats_backbone'][0].shape == (6, 128)
    assert 'wavelet_diagnostics' not in actual


def test_stage_range_wavelet_does_not_build_point_branch():
    module = RangeWaveletFusion(
        range_channels=6,
        wavelet_channels=8)
    assert not hasattr(module, 'point_projection')
    assert not hasattr(module, 'cross_attention')

    inputs = torch.randn(2, 6, 8, 10, requires_grad=True)
    output = module(inputs)
    assert output.shape == inputs.shape
    output.square().mean().backward()
    assert inputs.grad is not None
    assert torch.isfinite(inputs.grad).all()


def test_stage_range_wavelet_preserves_odd_spatial_shapes():
    module = RangeWaveletFusion(range_channels=6, wavelet_channels=8)
    inputs = torch.randn(1, 6, 5, 7)
    assert module(inputs).shape == inputs.shape

@pytest.mark.parametrize(
    'config_path',
    [
        'configs/rvwnet/rvwnet-semantickitti-wavelet-allone_seg.py',
        'configs/rvwnet/rvwnet-nuscenes-wavelet-allone_seg.py',
    ])
def test_all_one_wavelet_configs_select_all_one_mask(config_path):
    config = Config.fromfile(config_path)

    assert config.model.backbone.context_cfg.occupancy_mode == 'all_one'


@pytest.mark.parametrize(
    'config_path',
    [
        'configs/rvwnet/rvwnet-semantickitti-wavelet_seg.py',
        'configs/rvwnet/rvwnet-nuscenes-wavelet_seg.py',
    ])
def test_real_wavelet_configs_keep_real_mask(config_path):
    config = Config.fromfile(config_path)

