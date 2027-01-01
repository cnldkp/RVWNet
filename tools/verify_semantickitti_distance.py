#!/usr/bin/env python3
"""Independently verify exported distance metrics and selected source frames.

Does not import the evaluator: GT mapping comes from the config snapshot,
distance masks use hypot, and confusion matrices use histogram2d.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def verify(result_dir):
    directory = Path(result_dir)
    manifest = json.loads((directory / 'run_manifest.json').read_text())
    checks = []
    for name, expected in manifest['artifact_sha256'].items():
        assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == expected, name
    checks.append('All evaluator-manifest artifact SHA-256 hashes match')
    total_file = np.load(directory / 'confusion_matrices.npz', allow_pickle=False)
    frame_file = np.load(directory / 'per_frame_confusion.npz', allow_pickle=False)
    total = total_file['confusion']
    local = frame_file['confusion']
    model_names = total_file['models'].tolist()
    intervals = total_file['intervals'].tolist()
    frames = frame_file['frames'].tolist()
    np.testing.assert_array_equal(local.sum(axis=0, dtype=np.int64), total)
    assert len(frames) == manifest['frames']
    assert frames == sorted(set(frames))
    assert frames[0] == manifest['frame_first'] and frames[-1] == manifest['frame_last']
    assert (total[:, :, 19, :] == 0).all()
    # Main distance bins are disjoint subsets of all-distance diagnostics.
    assert (total[:, :5].sum(axis=1) <= total[:, 5]).all()
    counts = frame_file['point_counts'].sum(axis=0)
    for m in range(len(model_names)):
        np.testing.assert_array_equal(total[m].sum(axis=(1, 2)), counts[:, 1])
    checks.append('Every frame aggregates exactly; confusion mass equals valid-GT point counts')

    with (directory / 'summary.csv').open() as handle:
        summaries = list(csv.DictReader(handle))
    ious = np.full((len(model_names), 6, 19), np.nan)
    for m, model in enumerate(model_names):
        for b, interval in enumerate(intervals):
            c = total[m, b]
            tp = np.diag(c)[:19]
            union = c.sum(axis=0)[:19] + c.sum(axis=1)[:19] - tp
            populated = union > 0
            ious[m, b, populated] = tp[populated] / union[populated]
            recomputed = float(np.nanmean(ious[m, b]) * 100)
            np.testing.assert_allclose(float(summaries[b][model]), recomputed, rtol=0, atol=1e-12)
            assert int(summaries[b][model + '_classes_with_union']) == populated.sum()
            assert int(summaries[b][model + '_ignore_predictions']) == c[:19, 19].sum()
    for b, row in enumerate(summaries):
        assert row['distance_interval'] == intervals[b]
        assert int(row['all_points']) == counts[b, 0]
        assert int(row['valid_gt_points']) == counts[b, 1]
        np.testing.assert_allclose(float(row['delta_miou_pp']),
                                   float(row['RVWNet (ours)']) - float(row['baseline']),
                                   rtol=0, atol=1e-12)
    with (directory / 'per_class_iou.csv').open() as handle:
        for row in csv.DictReader(handle):
            m = model_names.index(row['model'])
            b = intervals.index(row['distance_interval'])
            cls = int(row['class_id'])
            np.testing.assert_allclose(float(row['iou_percent']), 100 * ious[m, b, cls],
                                       rtol=0, atol=1e-12, equal_nan=True)
            assert int(row['union']) == int(row['tp']) + int(row['fp']) + int(row['fn'])
    checks.append('Independent row/column arithmetic matches every summary and class IoU to 1e-12 percent')

    with (directory / 'input_manifest.csv').open() as handle:
        inputs = {r['relative_path']: r for r in csv.DictReader(handle)}
    assert len(inputs) == len(frames) * (len(model_names) + 2)
    root = Path(manifest['data_root'])
    tree = ast.parse((directory / 'dataset_config_snapshot.py').read_text())
    mapping = next(ast.literal_eval(n.value) for n in tree.body
                   if isinstance(n, ast.Assign) and any(
                       isinstance(t, ast.Name) and t.id == 'labels_map' for t in n.targets))
    lut = np.full(65536, -1, dtype=np.int64)
    for raw, learning in mapping.items():
        lut[raw] = learning
    selected = sorted(set([0, len(frames) // 2, len(frames) - 1]))
    edges = [0, 20, 25, 30, 40, 50]
    verified_inputs = 0

    def read_checked(relative_path, dtype):
        nonlocal verified_inputs
        content = (root / relative_path).read_bytes()
        recorded = inputs[relative_path]
        assert len(content) == int(recorded['size_bytes'])
        assert hashlib.sha256(content).hexdigest() == recorded['sha256']
        verified_inputs += 1
        return np.frombuffer(content, dtype=dtype)

    for f in selected:
        frame = frames[f]
        seq = manifest['sequence']
        xyz = read_checked(f'{seq}/velodyne/{frame}.bin', '<f4').reshape(-1, 4)
        gt = lut[read_checked(f'{seq}/labels/{frame}.label', '<u4') % 65536]
        assert (gt >= 0).all()
        radius = np.hypot(xyz[:, 0].astype(np.float64), xyz[:, 1].astype(np.float64))
        masks = [(radius >= lo) & (radius < hi) for lo, hi in zip(edges[:-1], edges[1:])]
        masks.append(np.ones(len(gt), dtype=bool))
        for m, model in enumerate(model_names):
            pred = read_checked(manifest['models'][model] + f'/{frame}.label', '<u4')
            for b, mask in enumerate(masks):
                use = mask & (gt != 19)
                hist, _, _ = np.histogram2d(gt[use], pred[use],
                                            bins=[np.arange(21)-0.5, np.arange(21)-0.5])
                np.testing.assert_array_equal(hist, local[f, m, b])
    checks.append(f'Independent hypot masks and histogram2d match {len(selected)} source frames, all models/bins')
    checks.append(f'Checked source content hashes for {verified_inputs} sampled input files')
    report = dict(status='PASS', checks=checks, frames=len(frames),
                  selected_frames=[frames[f] for f in selected], sampled_inputs=verified_inputs,
                  summary_absolute_tolerance_percent=1e-12,
                  scope='Metric arithmetic and sampled source correctness; no training/checkpoint provenance claim')
    (directory / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
    (directory / 'verifier_snapshot.py').write_bytes(Path(__file__).read_bytes())
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', type=Path, required=True)
    verify(parser.parse_args().result_dir)
