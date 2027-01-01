#!/usr/bin/env python3
"""Export trained encoder/projection features under explicit KITTI calibration.

Stops before learned subband updates. This is a checkpoint-conditioned feature
probe, not a full segmentation prediction.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encoder_config_from_checkpoint(text):
    """Read historical encoder kwargs from the checkpoint's concatenated cfg.

    MMEngine saves source-file headers here; the concatenation is not executable
    Python. Extract just the literal encoder dictionary, never execute cfg text.
    """
    start = text.index('model = dict(\n    type=')
    source = text[start:]
    start = source.index('voxel_encoder=dict(') + len('voxel_encoder=')
    bracket = source.index('(', start)
    depth = 1
    end = bracket + 1
    while depth:
        if source[end] == '(':
            depth += 1
        elif source[end] == ')':
            depth -= 1
        end += 1
    node = ast.parse(source[start:end], mode='eval').body

    def literal(value):
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == 'dict':
            if value.args or any(k.arg is None for k in value.keywords):
                raise ValueError('Only literal keyword dictionaries are allowed')
            return {k.arg: literal(k.value) for k in value.keywords}
        return ast.literal_eval(value)

    result = literal(node)
    if result.pop('type') != 'FrustumFeatureEncoder':
        raise ValueError('Expected a FrustumFeatureEncoder checkpoint')
    return result


def export_features(checkpoint, frame, output_dir, device='cuda:0'):
    from rvwnet.models.voxel_encoders.frustum_encoder import FrustumFeatureEncoder
    from rvwnet.models.backbones.haar_wavelet import HaarDWT2D, HaarIDWT2D
    from rvwnet.models.data_preprocessors.hough_voting import point_cloud_to_range_image_KITTI

    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    state = saved['state_dict']
    config = encoder_config_from_checkpoint(saved['meta']['cfg'])
    encoder = FrustumFeatureEncoder(**config)
    prefix = 'voxel_encoder.'
    encoder_state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    # Fail on any missing, unexpected or incompatible learned encoder tensors.
    encoder.load_state_dict(encoder_state, strict=True)
    prefix = 'backbone.wavelet_refinement.input_projection.'
    projection_state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    weight = projection_state['weight']
    out_channels, in_channels, kh, kw = weight.shape
    if (kh, kw) != (1, 1):
        raise ValueError('Expected the trained 1x1 input projection')
    projection = torch.nn.Conv2d(in_channels, out_channels, 1, bias='bias' in projection_state)
    projection.load_state_dict(projection_state, strict=True)
    points = np.fromfile(frame, dtype=np.float32)
    if not points.size or points.size % 4 or not np.isfinite(points).all():
        raise ValueError('Frame must contain finite KITTI XYZI records')
    points = points.reshape(-1, 4)
    projector = point_cloud_to_range_image_KITTI(width=1024)
    cols, rows = projector(torch.from_numpy(points.copy()))
    rows, cols = rows.numpy().astype(np.int64), cols.numpy().astype(np.int64)
    coordinates = np.column_stack((np.zeros(len(rows), dtype=np.int64), rows, cols))
    encoder = encoder.to(device).eval()
    projection = projection.to(device).eval()
    with torch.inference_mode():
        encoded = encoder({'voxels': torch.from_numpy(points.copy()).to(device),
                           'coors': torch.from_numpy(coordinates).to(device)})
        feats, coors = encoded['voxel_feats'], encoded['voxel_coors']
        if feats.shape[1] != in_channels:
            raise ValueError('Encoder output and projection input dimensions differ')
        features = feats.new_zeros((1, in_channels, 64, 1024))
        features[coors[:, 0], :, coors[:, 1], coors[:, 2]] = feats
        occupancy = feats.new_zeros((64, 1024))
        occupancy[coors[:, 1], coors[:, 2]] = 1
        projected = projection(features)
        bands = HaarDWT2D()(projected)
        reconstruction = HaarIDWT2D()(*bands)
        roundoff_bound = float(projected.abs().max()) * torch.finfo(projected.dtype).eps * 8
        torch.testing.assert_close(reconstruction, projected, rtol=0, atol=roundoff_bound)
        arrays = {'input_features': features[0].cpu().numpy(),
                  'projected_features': projected[0].cpu().numpy(),
                  'occupancy': occupancy.cpu().numpy()}
        arrays.update({name: tensor[0].cpu().numpy() for name, tensor in zip(('LL', 'LH', 'HL', 'HH'), bands)})
        error = float((reconstruction - projected).abs().max())
    for key, array in arrays.items():
        if not np.isfinite(array).all():
            raise ValueError(f'Nonfinite values in {key}')
    output_dir.mkdir(parents=True, exist_ok=True)
    archive = output_dir / 'model_features.npz'
    np.savez_compressed(archive, **arrays)
    metadata = {
        'kind': 'checkpoint-conditioned feature probe',
        'checkpoint': str(checkpoint.resolve()), 'checkpoint_sha256': sha256(checkpoint),
        'checkpoint_iteration': saved['meta'].get('iter'),
        'frame': str(frame.resolve()), 'frame_sha256': sha256(frame),
        'encoder_config': config,
        'checkpoint_encoder_load': 'strict, all encoder tensors matched',
        'checkpoint_projection_load': 'strict, all 1x1 projection tensors matched',
        'projection': 'Current repository point_cloud_to_range_image_KITTI, same projector class as FrustumRangePreprocessor',
        'scope_limitation': 'This probe loads compatible trained encoder/projection weights and uses the current KITTI projector. It stops before learned subband updates and does not run a full segmentation prediction or establish the historical training-code version.',
        'layer': 'backbone.wavelet_refinement.input_projection / original Haar subbands',
        'scope': 'Trained feature encoder + trained 1x1 projection + fixed Haar; stops before subband updates',
        'shapes': {k: list(v.shape) for k, v in arrays.items()},
        'max_reconstruction_error': error,
        'float32_reconstruction_roundoff_bound': roundoff_bound,
        'archive_sha256': sha256(archive),
        'script_sha256': sha256(__file__),
        'source_sha256': {name: sha256(ROOT / name) for name in (
            'rvwnet/models/voxel_encoders/frustum_encoder.py',
            'rvwnet/models/backbones/haar_wavelet.py',
            'rvwnet/models/backbones/mask_aware_wavelet.py',
            'rvwnet/models/data_preprocessors/hough_voting.py',
            'rvwnet/models/data_preprocessors/data_preprocessor.py')},
    }
    (output_dir / 'model_features_metadata.json').write_text(
        json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(metadata, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path,
                        default=ROOT / 'test_output/kitti-full-pre/best_miou_iter_54000.pth')
    parser.add_argument('--frame', type=Path,
                        default=Path('data/semantickitti/sequences/08/velodyne/000000.bin'))
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'visualizations/figure3_comparison')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    export_features(args.checkpoint, args.frame, args.output_dir, args.device)


if __name__ == '__main__':
    main()
