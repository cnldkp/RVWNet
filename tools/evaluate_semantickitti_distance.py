#!/usr/bin/env python3
"""Re-evaluate exported SemanticKITTI learning-ID predictions by XY distance.

Run with the RVWNet environment; requires only NumPy. Ground truth is
packed raw SemanticKITTI uint32, while predictions are uint32 learning IDs 0..19.
No retraining or model selection is performed.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def get_git_metadata(repo):
    """Return optional provenance for checkouts, worktrees and source archives."""
    metadata = dict(git_head=None, git_dirty_state='unavailable')
    git_path = repo / '.git'
    if not git_path.exists():
        return metadata
    if git_path.is_dir():
        command = ['git', '--git-dir=' + str(git_path),
                   '--work-tree=' + str(repo)]
    else:
        command = ['git', '-C', str(repo)]
    try:
        revision = subprocess.run(
            command + ['rev-parse', '--verify', 'HEAD'],
            capture_output=True, text=True, timeout=10)
        if revision.returncode == 0:
            metadata['git_head'] = revision.stdout.strip()
        status = subprocess.run(
            command + ['status', '--porcelain'],
            capture_output=True, text=True, timeout=10)
        if status.returncode == 0:
            metadata['git_dirty_state'] = 'dirty' if status.stdout else 'clean'
    except (OSError, subprocess.TimeoutExpired):
        pass
    return metadata



EDGES = np.array([0, 20, 25, 30, 40, 50], dtype=np.float64)
INTERVALS = ['[0,20)m', '[20,25)m', '[25,30)m', '[30,40)m', '[40,50)m', 'all distances']
CLASSES = ['car', 'bicycle', 'motorcycle', 'truck', 'other-vehicle', 'person',
           'bicyclist', 'motorcyclist', 'road', 'parking', 'sidewalk',
           'other-ground', 'building', 'fence', 'vegetation', 'trunk', 'terrain',
           'pole', 'traffic-sign']
RAW_TO_TRAIN = {
    0: 19, 1: 19, 10: 0, 11: 1, 13: 4, 15: 2, 16: 4, 18: 3, 20: 4,
    30: 5, 31: 6, 32: 7, 40: 8, 44: 9, 48: 10, 49: 11, 50: 12, 51: 13,
    52: 19, 60: 8, 70: 14, 71: 15, 72: 16, 80: 17, 81: 18, 99: 19,
    252: 0, 253: 6, 254: 5, 255: 7, 256: 4, 257: 4, 258: 3, 259: 4,
}
GT_LUT = np.full(65536, -1, dtype=np.int64)
for _raw, _train in RAW_TO_TRAIN.items():
    GT_LUT[_raw] = _train
PRIMARY_MODELS = {
    'baseline': 'baseline/labels',
    'MAWR-only': 'baseline_mawr/labels',
    'AWC-only': 'baseline_awc/labels',
    'RVWNet (ours)': 'baseline_full/labeles',
}
ALTERNATIVES = {
    'full_0 (supplementary)': 'baseline_full_0/labels',
    'full_allone (supplementary)': 'baseline_full_allone/labels',
}


def distance_bins(points):
    """Five half-open XY-radius bins; -1 means radius >= 50 metres."""
    xyz = np.asarray(points)[:, :3].astype(np.float64)
    if xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError('XYZ coordinates must be finite with shape (N, >=3)')
    squared = xyz[:, 0] ** 2 + xyz[:, 1] ** 2
    # Squared bounds avoid sqrt rounding at exact bin boundaries.
    bins = np.searchsorted(EDGES ** 2, squared, side='right') - 1
    bins[bins == 5] = -1
    return bins


def map_ground_truth(packed):
    """Strip instance bits and map only the raw ground-truth semantic IDs."""
    semantic = np.asarray(packed, dtype=np.uint32) & 0xFFFF
    mapped = GT_LUT[semantic]
    if (mapped < 0).any():
        raise ValueError(f'Unknown raw semantic IDs: {np.unique(semantic[mapped < 0])}')
    return mapped


def confusion_by_distance(gt, pred, bins):
    """Rows = GT, columns = prediction. Keep ignore prediction column 19."""
    gt, pred, bins = np.asarray(gt), np.asarray(pred), np.asarray(bins)
    if gt.ndim != 1 or gt.shape != pred.shape or gt.shape != bins.shape:
        raise ValueError('GT, predictions, bins must have the same 1D shape')
    if not np.issubdtype(pred.dtype, np.integer) or ((pred < 0) | (pred > 19)).any():
        raise ValueError('Predictions must be integer learning IDs in 0..19')
    if ((gt < 0) | (gt > 19)).any() or ((bins < -1) | (bins > 4)).any():
        raise ValueError('Invalid GT or distance bin IDs')
    valid = gt != 19
    codes = (20 * gt[valid] + pred[valid]).astype(np.int64)
    in_range = bins[valid] >= 0
    out = np.zeros((6, 20, 20), dtype=np.int64)
    out[:5] = np.bincount(
        400 * bins[valid][in_range] + codes[in_range], minlength=2000).reshape(5, 20, 20)
    out[5] = np.bincount(codes, minlength=400).reshape(20, 20)
    return out


def metrics_from_confusion(confusion):
    """Match project nanmean semantics, retaining FN from ignore predictions.

    Also export a fixed-19 zero-for-empty diagnostic. On this evaluation, check
    classes_with_union to establish whether the policies give identical results.
    """
    c = np.asarray(confusion, dtype=np.int64)
    tp = np.diag(c)[:19]
    support = c[:19, :].sum(axis=1)
    fp = c[:19, :19].sum(axis=0) - tp
    fn = support - tp
    union = tp + fp + fn
    iou = np.full(19, np.nan)
    np.divide(tp, union, out=iou, where=union > 0)
    present = int((union > 0).sum())
    return dict(iou=iou, tp=tp, fp=fp, fn=fn, support=support, union=union,
                miou=float(np.nanmean(iou)) if present else float('nan'),
                miou_fixed19=float(np.nan_to_num(iou).mean()),
                classes_with_union=present, valid_points=int(support.sum()),
                ignore_predictions=int(c[:19, 19].sum()))


def discover_frames(root, sequence, models):
    """Require identical frame IDs and byte-level point counts across all inputs."""
    root = Path(root)
    point_dir = root / sequence / 'velodyne'
    frames = sorted(p.stem for p in point_dir.glob('*.bin'))
    if not frames:
        raise ValueError(f'No point cloud frames in {point_dir}')
    expected = set(frames)
    for folder in [root / sequence / 'labels'] + [root / p for p in models.values()]:
        found = {p.stem for p in folder.glob('*.label')}
        if found != expected:
            raise ValueError(f'Frame coverage mismatch: {folder}; '
                             f'missing={sorted(expected - found)[:10]}, '
                             f'extra={sorted(found - expected)[:10]}')
        for frame in frames:
            point_size = (point_dir / f'{frame}.bin').stat().st_size
            label_size = (folder / f'{frame}.label').stat().st_size
            if not point_size or point_size % 16 or label_size * 4 != point_size:
                raise ValueError(f'Point/label size mismatch: {folder}/{frame}')
    return frames


def read_array(path, dtype, root, writer):
    payload = path.read_bytes()
    writer.writerow([path.relative_to(root).as_posix(), len(payload),
                     hashlib.sha256(payload).hexdigest()])
    return np.frombuffer(payload, dtype=dtype)


def save_metrics(output, model_names, frames, aggregate, per_frame, counts):
    summary = []
    with (output / 'per_class_iou.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['model', 'distance_interval', 'class_id', 'class',
                         'tp', 'fp', 'fn', 'gt_points', 'union', 'iou_percent'])
        for b, interval in enumerate(INTERVALS):
            row = {'distance_interval': interval, 'all_points': int(counts[:, b, 0].sum()),
                   'valid_gt_points': int(counts[:, b, 1].sum())}
            for m, model in enumerate(model_names):
                stats = metrics_from_confusion(aggregate[m, b])
                row[model] = 100 * stats['miou']
                row[model + '_fixed19'] = 100 * stats['miou_fixed19']
                row[model + '_classes_with_union'] = stats['classes_with_union']
                row[model + '_ignore_predictions'] = stats['ignore_predictions']
                for cls, name in enumerate(CLASSES):
                    writer.writerow([model, interval, cls, name, stats['tp'][cls],
                                     stats['fp'][cls], stats['fn'][cls],
                                     stats['support'][cls], stats['union'][cls],
                                     100 * stats['iou'][cls]])
            row['delta_miou_pp'] = row['RVWNet (ours)'] - row['baseline']
            summary.append(row)
    with (output / 'summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    with (output / 'per_frame_metrics.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['frame', 'model', 'distance_interval', 'all_points',
                         'valid_gt_points', 'miou_percent', 'classes_with_union',
                         'ignore_predictions'])
        for f, frame in enumerate(frames):
            for m, model in enumerate(model_names):
                for b, interval in enumerate(INTERVALS):
                    stats = metrics_from_confusion(per_frame[f, m, b])
                    writer.writerow([frame, model, interval, *counts[f, b],
                                     100 * stats['miou'], stats['classes_with_union'],
                                     stats['ignore_predictions']])
    np.savez_compressed(output / 'confusion_matrices.npz',
                        confusion=aggregate, models=np.array(model_names),
                        intervals=np.array(INTERVALS), classes=np.array(CLASSES))
    np.savez_compressed(output / 'per_frame_confusion.npz',
                        confusion=per_frame, frames=np.array(frames),
                        models=np.array(model_names), intervals=np.array(INTERVALS),
                        point_counts=counts)
    lines = ['| Distance interval | baseline | MAWR-only | AWC-only | RVWNet (ours) | ΔmIoU (pp) |',
             '|---|---:|---:|---:|---:|---:|']
    for row in summary[:5]:
        values = ' | '.join(f'{row[m]:.1f}' for m in PRIMARY_MODELS)
        delta = row['delta_miou_pp']
        lines.append(f"| {row['distance_interval']} | {values} | {delta:+.1f} |")
    table = '\n'.join(lines) + '\n'
    (output / 'table5.md').write_text(table, encoding='utf-8')
    latex = [r'\begin{table*}[t]', r'\centering',
             r'\caption{Segmentation performance across horizontal distance intervals on the SemanticKITTI validation sequence 08 (4,071 frames; mIoU, \%). '
             r'Distance is $\sqrt{x^2+y^2}$; intervals are half-open. '
             r'$\Delta$mIoU is RVWNet minus baseline in percentage points.}',
             r'\label{tab:distance_ablation}', r'\begin{tabular}{lrrrrr}', r'\hline',
             r'Distance interval & baseline & MAWR-only & AWC-only & RVWNet (ours) & $\Delta$mIoU \\', r'\hline']
    for row in summary[:5]:
        cells = [row['distance_interval']] + [f'{row[m]:.1f}' for m in PRIMARY_MODELS]
        cells.append(f"{row['delta_miou_pp']:+.1f}")
        latex.append(' & '.join(cells) + r' \\')
    latex += [r'\hline', r'\end{tabular}', r'\end{table*}']
    (output / 'table5.tex').write_text('\n'.join(latex) + '\n', encoding='utf-8')
    print(table, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('pre_labels/kitti_data'))
    parser.add_argument('--sequence', default='08')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--include-alternatives', action='store_true')
    args = parser.parse_args()
    root = args.data_root.resolve()
    models = dict(PRIMARY_MODELS)
    if args.include_alternatives:
        models.update(ALTERNATIVES)
    started = datetime.now(timezone.utc).isoformat()
    timer = time.monotonic()
    repo = Path(__file__).resolve().parents[1]
    config = repo / 'configs/_base_/datasets/semantickitti_seg.py'
    config_text = config.read_text()
    mapping = next(ast.literal_eval(n.value) for n in ast.parse(config_text).body
                   if isinstance(n, ast.Assign) and any(
                       isinstance(t, ast.Name) and t.id == 'labels_map' for t in n.targets))
    if mapping != RAW_TO_TRAIN:
        raise ValueError('Evaluator GT mapping differs from project dataset config')
    frames = discover_frames(root, args.sequence, models)
    print(f'Validated frame names and sizes: {len(frames)} frames, {len(models)} models.', flush=True)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    aggregate = np.zeros((len(models), 6, 20, 20), dtype=np.int64)
    per_frame = np.zeros((len(frames), len(models), 6, 20, 20), dtype=np.uint32)
    counts = np.zeros((len(frames), 6, 2), dtype=np.int64)
    (output / 'evaluator_snapshot.py').write_bytes(Path(__file__).read_bytes())
    (output / 'dataset_config_snapshot.py').write_text(config_text)
    with (output / 'input_manifest.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['relative_path', 'size_bytes', 'sha256'])
        for f, frame in enumerate(frames):
            xyz = read_array(root / args.sequence / 'velodyne' / f'{frame}.bin',
                             '<f4', root, writer).reshape(-1, 4)
            packed = read_array(root / args.sequence / 'labels' / f'{frame}.label',
                                '<u4', root, writer)
            gt = map_ground_truth(packed)
            bins = distance_bins(xyz)
            for b in range(6):
                mask = bins == b if b < 5 else np.ones(len(gt), dtype=bool)
                counts[f, b] = [mask.sum(), (mask & (gt != 19)).sum()]
            for m, folder in enumerate(models.values()):
                pred = read_array(root / folder / f'{frame}.label', '<u4', root, writer)
                cm = confusion_by_distance(gt, pred, bins)
                aggregate[m] += cm
                per_frame[f, m] = cm
            if (f + 1) % 100 == 0 or f == len(frames) - 1:
                print(f'{f+1}/{len(frames)} frames; elapsed {time.monotonic()-timer:.1f}s', flush=True)
    save_metrics(output, list(models), frames, aggregate, per_frame, counts)
    artifact_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in output.iterdir() if p.is_file()}
    git_metadata = get_git_metadata(repo)
    metadata = dict(
        status='completed', started_at=started, ended_at=datetime.now(timezone.utc).isoformat(),
        wall_seconds=time.monotonic()-timer, sequence=args.sequence, frames=len(frames),
        frame_first=frames[0], frame_last=frames[-1], data_root=str(root), models=models,
        gt_encoding='little-endian uint32; semantic = packed & 0xFFFF; project RAW_TO_TRAIN',
        prediction_encoding='little-endian uint32 learning IDs 0..19; 19 = ignore',
        distance='sqrt(x*x+y*y); float64 squared-distance comparison; ignore z',
        edges_metres=EDGES.tolist(), intervals=INTERVALS,
        metric='pooled split confusion -> per-class TP/(TP+FP+FN) -> nanmean over 19 foreground classes',
        absent_class_policy='NaN if union=0; excluded from nanmean; fixed19 zero-policy also exported',
        ignore_policy='Drop only GT=19; prediction=19 on valid GT contributes FN',
        delta='unrounded RVWNet mIoU minus baseline; percentage points',
        precision='integer confusion, float64 metrics, one-decimal presentation',
        classes=CLASSES, raw_to_train=RAW_TO_TRAIN, argv=sys.argv,
        python=sys.version, numpy=np.__version__, platform=platform.platform(),
        python_executable=sys.executable, **git_metadata,
        prediction_checkpoint_provenance='UNKNOWN: not supplied with prediction folders',
        training_reproduced=False, random_seed='not applicable: deterministic evaluation',
        artifact_sha256=artifact_hashes)
    (output / 'run_manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Saved evaluation artifacts to {output}', flush=True)


if __name__ == '__main__':
    main()
