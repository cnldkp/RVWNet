#!/usr/bin/env python3
"""Evaluate four predeclared horizontal-distance partitions from one input pass."""

from __future__ import annotations

import argparse
import ast
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.evaluate_semantickitti_distance import (
    CLASSES, PRIMARY_MODELS, RAW_TO_TRAIN, discover_frames, map_ground_truth,
    metrics_from_confusion, read_array,
)


ATOMIC_EDGES = np.r_[np.arange(0, 85, 5), np.inf]
SCHEMES = {
    'uniform_5m': ATOMIC_EDGES,
    'uniform_10m': np.r_[np.arange(0, 90, 10), np.inf],
    'uniform_20m': np.array([0, 20, 40, 60, 80, np.inf]),
    'original_extended': np.array([0, 20, 25, 30, 40, 50, 60, 80, np.inf]),
}


def atomic_confusion(points, gt, pred):
    """17 annuli [0,5), ... [75,80), [80,infinity); GT rows, pred columns."""
    xyz = np.asarray(points)[:, :3].astype(np.float64)
    gt, pred = np.asarray(gt), np.asarray(pred)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all()
            or gt.ndim != 1 or gt.shape != pred.shape or len(gt) != len(xyz)):
        raise ValueError('Finite XYZ and aligned 1D GT/predictions required')
    if (not np.issubdtype(pred.dtype, np.integer)
            or ((pred < 0) | (pred > 19)).any() or ((gt < 0) | (gt > 19)).any()):
        raise ValueError('GT and predictions must be learning IDs 0..19')
    squared = xyz[:, 0]**2 + xyz[:, 1]**2
    bins = np.searchsorted(ATOMIC_EDGES**2, squared, side='right') - 1
    valid = gt != 19
    codes = (400*bins[valid] + 20*gt[valid] + pred[valid]).astype(np.int64)
    cm = np.bincount(codes, minlength=17*400).reshape(17, 20, 20)
    counts = np.column_stack([np.bincount(bins, minlength=17),
                              np.bincount(bins[valid], minlength=17)])
    return cm, counts


def rebin_confusion(confusion, counts, edges):
    """Merge atomic integer matrices; never average interval-level IoUs."""
    edges = np.asarray(edges, dtype=np.float64)
    if (edges.ndim != 1 or len(edges) < 2 or edges[0] != 0
            or not np.isposinf(edges[-1]) or not np.all(np.diff(edges) > 0)
            or not np.isin(edges, ATOMIC_EDGES).all()):
        raise ValueError('Edges must increase from zero to infinity on the 5m grid')
    indices = np.searchsorted(ATOMIC_EDGES, edges)
    return (np.stack([confusion[a:b].sum(axis=0) for a, b in zip(indices[:-1], indices[1:])]),
            np.stack([counts[a:b].sum(axis=0) for a, b in zip(indices[:-1], indices[1:])]))


def interval_name(lo, hi):
    return f'[{lo:g},{hi:g})m' if np.isfinite(hi) else f'[{lo:g},inf)m'


def write_tables(output, total, counts, models=PRIMARY_MODELS):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    model_names = list(models)
    all_rows, class_rows = [], []
    plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'pdf.fonttype': 42})
    for scheme, edges in SCHEMES.items():
        merged = [rebin_confusion(c, counts, edges) for c in total]
        scheme_rows = []
        for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            point_counts = merged[0][1][b]
            row = dict(scheme=scheme, distance_interval=interval_name(lo, hi),
                       all_points=int(point_counts[0]), valid_gt_points=int(point_counts[1]))
            for m, name in enumerate(model_names):
                stats = metrics_from_confusion(merged[m][0][b])
                row[name] = 100*stats['miou']
                row[name+'_classes_with_union'] = stats['classes_with_union']
                row[name+'_fixed19'] = 100*stats['miou_fixed19']
                row[name+'_ignore_predictions'] = stats['ignore_predictions']
                for k, cls in enumerate(CLASSES):
                    class_rows.append([scheme, row['distance_interval'], name, cls,
                                       stats['tp'][k], stats['fp'][k], stats['fn'][k],
                                       stats['union'][k], 100*stats['iou'][k]])
            row['delta_miou_pp'] = row[model_names[-1]]-row['baseline']
            scheme_rows.append(row)
        all_rows.extend(scheme_rows)
        with (output / f'{scheme}.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(scheme_rows[0]))
            writer.writeheader(); writer.writerows(scheme_rows)
        md = ['| Distance | baseline | MAWR-only | AWC-only | RVWNet | Delta (pp) | Valid GT points |',
              '|---|---:|---:|---:|---:|---:|---:|']
        cells = []
        for row in scheme_rows:
            values = [row['distance_interval']] + [f'{row[name]:.1f}' for name in model_names]
            values += [f"{row['delta_miou_pp']:+.1f}", f"{row['valid_gt_points']:,}"]
            cells.append(values); md.append('| '+' | '.join(values)+' |')
        (output / f'{scheme}.md').write_text('\n'.join(md)+'\n')
        fig, ax = plt.subplots(figsize=(9.3, 1.05+0.25*(len(cells)+1)))
        ax.axis('off')
        table = ax.table(cellText=cells, colLabels=['Distance', *model_names, 'Delta (pp)', 'Valid GT points'],
                         cellLoc='center', loc='center',
                         colWidths=[0.15, 0.10, 0.12, 0.12, 0.17, 0.12, 0.22])
        table.auto_set_font_size(False); table.set_fontsize(8.5); table.scale(1, 1.25)
        for (r, c), cell in table.get_celld().items():
            cell.visible_edges = 'TB' if r == 0 else ('B' if r == len(cells) else '')
            cell.set_linewidth(0.6)
        fig.suptitle(f'SemanticKITTI 08: {scheme.replace("_", " ")} (mIoU, %)', fontsize=11, y=0.98)
        fig.text(0.03, 0.025, 'Horizontal distance; half-open annuli; pooled confusion; '
                 '19-class nanmean. Scores are descriptive.\n'
                 f'Full model predictions: {models[model_names[-1]]}', fontsize=8)
        fig.subplots_adjust(left=0.03, right=0.97, bottom=0.10, top=0.88)
        for suffix in ('png', 'pdf'):
            fig.savefig(output / f'{scheme}.{suffix}', dpi=250, facecolor='white')
        plt.close(fig)
    with (output/'all_schemes.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
        writer.writeheader(); writer.writerows(all_rows)
    with (output/'per_class_iou.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['scheme', 'distance_interval', 'model', 'class', 'tp', 'fp', 'fn', 'union', 'iou_percent'])
        writer.writerows(class_rows)
    return all_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('pre_labels/kitti_data'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--previous-result', type=Path)
    parser.add_argument('--full-model-dir', default=PRIMARY_MODELS['RVWNet (ours)'],
                        help='Prediction label directory relative to --data-root')
    args = parser.parse_args()
    started, timer = datetime.now(timezone.utc).isoformat(), time.monotonic()
    root, output = args.data_root.resolve(), args.output_dir.resolve()
    models = dict(PRIMARY_MODELS)
    models['RVWNet (ours)'] = (root / args.full_model_dir).resolve().relative_to(root).as_posix()
    config_path = Path(__file__).resolve().parents[1]/'configs/_base_/datasets/semantickitti_seg.py'
    config = config_path.read_text()
    mapping = next(ast.literal_eval(n.value) for n in ast.parse(config).body
                   if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name)
                   and t.id == 'labels_map' for t in n.targets))
    if mapping != RAW_TO_TRAIN:
        raise ValueError('Ground-truth mapping differs from dataset configuration')
    frames = discover_frames(root, '08', models)
    output.mkdir(parents=True, exist_ok=False)
    per_frame = np.zeros((len(frames), 4, 17, 20, 20), dtype=np.uint32)
    counts = np.zeros((len(frames), 17, 2), dtype=np.int64)
    print(f'Started {len(frames)} frames; four predeclared schemes and four models.', flush=True)
    sample_indices = {0, len(frames)//2, len(frames)-1}
    independent_checks = 0
    with (output/'input_manifest.csv').open('w', newline='') as handle:
        writer = csv.writer(handle); writer.writerow(['relative_path', 'size_bytes', 'sha256'])
        for f, frame in enumerate(frames):
            xyz = read_array(root/'08/velodyne'/f'{frame}.bin', '<f4', root, writer).reshape(-1, 4)
            gt = map_ground_truth(read_array(root/'08/labels'/f'{frame}.label', '<u4', root, writer))
            for m, folder in enumerate(models.values()):
                pred = read_array(root/folder/f'{frame}.label', '<u4', root, writer)
                cm, count = atomic_confusion(xyz, gt, pred)
                per_frame[f, m] = cm
                counts[f] = count
                if f in sample_indices:
                    radius = np.hypot(xyz[:, 0].astype(np.float64), xyz[:, 1].astype(np.float64))
                    for b, (lo, hi) in enumerate(zip(ATOMIC_EDGES[:-1], ATOMIC_EDGES[1:])):
                        mask = (radius >= lo) & (radius < hi) & (gt != 19)
                        hist, _, _ = np.histogram2d(gt[mask], pred[mask], bins=[np.arange(21)-0.5]*2)
                        np.testing.assert_array_equal(cm[b], hist)
                        independent_checks += 1
            if (f+1)%100 == 0 or f == len(frames)-1:
                print(f'{f+1}/{len(frames)}; {time.monotonic()-timer:.1f}s', flush=True)
    total, total_counts = per_frame.sum(axis=0, dtype=np.int64), counts.sum(axis=0)
    for m in range(4):
        np.testing.assert_array_equal(total[m].sum(axis=(1,2)), total_counts[:,1])
    np.savez_compressed(output/'atomic_confusion.npz', confusion=total, edges=ATOMIC_EDGES,
                        models=np.array(list(models)), point_counts=total_counts)
    np.savez_compressed(output/'per_frame_confusion.npz', confusion=per_frame,
                        frames=np.array(frames), edges=ATOMIC_EDGES, point_counts=counts)
    rows = write_tables(output, total, total_counts, models)
    previous_report = None
    if args.previous_result:
        with (args.previous_result/'input_manifest.csv').open() as handle:
            old = {r['relative_path']:r['sha256'] for r in csv.DictReader(handle)}
        with (output/'input_manifest.csv').open() as handle:
            current = {r['relative_path']:r['sha256'] for r in csv.DictReader(handle)}
        changed = [k for k,v in current.items() if old.get(k) != v]
        with (args.previous_result/'summary.csv').open() as handle:
            old_rows = list(csv.DictReader(handle))[:5]
        original = [r for r in rows if r['scheme']=='original_extended'][:5]
        previous_models = json.loads((args.previous_result/'run_manifest.json').read_text())['models']
        previous_by_folder = {folder: name for name, folder in previous_models.items()}
        previous_columns = {name: previous_by_folder.get(folder) for name, folder in models.items()}
        if not changed:
            if any(name is None for name in previous_columns.values()):
                raise ValueError('Previous result lacks a source-matched model column')
            for a,b in zip(old_rows,original):
                for name, old_name in previous_columns.items():
                    np.testing.assert_allclose(float(a[old_name]), b[name], rtol=0, atol=1e-12)
        previous_report = {'directory':str(args.previous_result), 'compared_inputs':len(current),
                           'changed_inputs':changed, 'original_bins_verified':not changed,
                           'previous_columns':previous_columns}
        (output/'comparison_to_previous.json').write_text(json.dumps(previous_report, indent=2)+'\n')
    manifest = dict(status='completed', started_at=started,
                    ended_at=datetime.now(timezone.utc).isoformat(), wall_seconds=time.monotonic()-timer,
                    frames=len(frames), models=models, distance='sqrt(x*x+y*y), float64 squared comparisons',
                    schemes={k:[float(e) if np.isfinite(e) else 'inf' for e in v] for k,v in SCHEMES.items()},
                    metric='pooled confusion; 19 foreground classes; exclude only GT=19; retain prediction=19 as FN',
                    zero_union_policy='nanmean excludes zero-union classes; fixed19 zero-filled scores also exported',
                    python=sys.version, numpy=np.__version__, platform=platform.platform(), argv=sys.argv,
                    independent_source_checks=independent_checks, previous_comparison=previous_report,
                    claim_scope='exploratory sensitivity to distance partition; no statistical significance or training reproduction claim')
    (output/'run_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    (output/'evaluator_snapshot.py').write_bytes(Path(__file__).read_bytes())
    (output/'dataset_config_snapshot.py').write_text(config)
    readme = ['# 多种水平距离分段实验', '',
              '距离为 `sqrt(x²+y²)`，不含高度 z；前后左右都计入同一圆环。区间左闭右开。',
              '一个点只进入每种方案的一个区间。80 米及更远统一放在 `[80,inf)`，没有丢弃。', '',
              '每个区间先汇总所有帧混淆矩阵，再计算各类 IoU 后取平均；不能直接平均小区间 mIoU。',
              f'RVWNet 使用用户指定的 `{models["RVWNet (ours)"]}`。全部四种分法在本次计算前固定，均完整报告。',
              '这些分法用于探索分段敏感性，不能把事后选出的有利区间当作预设结论。',
              '每个区间的有效类别数与固定19类诊断值见 CSV。若远距离只有少数有效类别，跨距离 mIoU 比较需谨慎。', '']
    for scheme in SCHEMES:
        readme += ['## '+scheme, '', (output/f'{scheme}.md').read_text(),
                   f'[PNG]({scheme}.png) · [PDF]({scheme}.pdf) · [CSV]({scheme}.csv)', '']
    readme += ['原始混淆矩阵、逐帧混淆矩阵、输入哈希、评测脚本快照均保留在本目录。']
    (output/'README.md').write_text('\n'.join(readme)+'\n')
    print((output/'uniform_10m.md').read_text(), flush=True)
    print(f'Saved {output}', flush=True)


if __name__ == '__main__':
    main()
