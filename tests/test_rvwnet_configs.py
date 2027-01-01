"""Check executable contracts between released configs and their model heads."""
from pathlib import Path

import pytest
import torch
from mmengine.config import Config
from mmdet3d.registry import MODELS
from mmdet3d.utils import register_all_modules


CONFIGS = sorted((Path(__file__).parents[1] / 'configs/rvwnet').glob('*.py'))


@pytest.mark.parametrize('config_path', CONFIGS, ids=lambda p: p.name)
def test_auxiliary_heads_accept_configured_backbone_features(config_path):
    register_all_modules(init_default_scope=True)
    cfg = Config.fromfile(str(config_path))
    channels = (cfg.model.backbone.fuse_channels[-1],) + tuple(
        cfg.model.backbone.out_channels)
    for head_cfg in cfg.model.auxiliary_head:
        head = MODELS.build(head_cfg).eval()
        features = [torch.randn(1, c, 2, 4) for c in channels]
        result = head({'voxel_feats': features})
        assert result['seg_logit'].shape == (1, head_cfg.num_classes, 2, 4)
    metric_hook = next(h for h in cfg.custom_hooks if h.type == 'SegMetricHook')
    assert metric_hook.num_classes == cfg.model.decode_head.num_classes
    assert metric_hook.ignore_index == cfg.model.decode_head.ignore_index
