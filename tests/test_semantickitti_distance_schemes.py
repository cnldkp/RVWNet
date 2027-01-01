import numpy as np
import pytest

from tools.evaluate_semantickitti_distance_schemes import (
    SCHEMES, atomic_confusion, rebin_confusion,
)


def test_atomic_annuli_include_boundaries_and_all_directions():
    xyz = np.array([[3, 4, 100], [-20, 0, 0], [0, -80, 0], [0, 0, 0]])
    gt = np.array([0, 0, 1, 19])
    pred = np.array([0, 19, 1, 0])
    cm, counts = atomic_confusion(xyz, gt, pred)
    assert cm.shape == (17, 20, 20)
    assert cm[1, 0, 0] == 1
    assert cm[4, 0, 19] == 1
    assert cm[16, 1, 1] == 1
    assert cm.sum() == 3
    assert counts.sum(axis=0).tolist() == [4, 3]
    assert counts[0].tolist() == [1, 0]


def test_rebin_sums_counts_before_iou_and_preserves_total():
    xyz = np.zeros((10, 3)); xyz[0, 0] = 1; xyz[1:, 0] = 6
    cm, counts = atomic_confusion(xyz, np.zeros(10, dtype=int), np.array([0]+[1]*9))
    for edges in SCHEMES.values():
        rebinned, point_counts = rebin_confusion(cm, counts, edges)
        np.testing.assert_array_equal(rebinned.sum(axis=0), cm.sum(axis=0))
        np.testing.assert_array_equal(point_counts.sum(axis=0), [10, 10])
    coarse, _ = rebin_confusion(cm, counts, SCHEMES['uniform_10m'])
    assert coarse[0, 0, 0] == 1
    assert coarse[0, 0, 1] == 9


def test_reject_invalid_coordinates_predictions_and_unaligned_edges():
    with pytest.raises(ValueError):
        atomic_confusion(np.array([[np.inf, 0, 0]]), np.array([0]), np.array([0]))
    with pytest.raises(ValueError):
        atomic_confusion(np.zeros((1, 3)), np.array([0]), np.array([20]))
    with pytest.raises(ValueError):
        rebin_confusion(np.zeros((17, 20, 20)), np.zeros((17, 2)), [0, 7, np.inf])


def test_cli_uses_selected_full_folder_and_matches_previous_by_source(tmp_path):
    import csv
    import hashlib
    import json
    from pathlib import Path
    import subprocess
    import sys

    root, output, previous = (tmp_path / name for name in ('data', 'result', 'previous'))
    folders = ['08/velodyne', '08/labels', 'baseline/labels', 'baseline_mawr/labels',
               'baseline_awc/labels', 'baseline_full_0/labels']
    for folder in folders:
        (root / folder).mkdir(parents=True)
    points = np.zeros((5, 4), dtype='<f4')
    points[:, 0] = [1, 21, 26, 31, 41]
    points.tofile(root / '08/velodyne/000000.bin')
    np.full(5, 10, dtype='<u4').tofile(root / '08/labels/000000.label')
    for folder in folders[2:]:
        np.full(5, 1 if folder == 'baseline_full_0/labels' else 0, dtype='<u4').tofile(
            root / folder / '000000.label')
    previous.mkdir()
    previous_models = {'baseline': 'baseline/labels', 'MAWR-only': 'baseline_mawr/labels',
                       'AWC-only': 'baseline_awc/labels', 'RVWNet (ours)': 'baseline_full/labeles',
                       'full_0 (supplementary)': 'baseline_full_0/labels'}
    (previous / 'run_manifest.json').write_text(json.dumps({'models': previous_models}))
    with (previous / 'input_manifest.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['relative_path', 'size_bytes', 'sha256'])
        for p in sorted(root.rglob('*')):
            if p.is_file():
                writer.writerow([p.relative_to(root).as_posix(), p.stat().st_size,
                                 hashlib.sha256(p.read_bytes()).hexdigest()])
    with (previous / 'summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(previous_models))
        writer.writeheader()
        for _ in range(5):
            writer.writerow({m: 0 if 'supplementary' in m else 100 for m in previous_models})
    subprocess.run([sys.executable, 'tools/evaluate_semantickitti_distance_schemes.py',
                    '--data-root', str(root), '--output-dir', str(output),
                    '--full-model-dir', 'baseline_full_0/labels', '--previous-result', str(previous)],
                   check=True, capture_output=True, cwd=str(Path(__file__).resolve().parents[1]))
    with (output / 'original_extended.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    assert float(rows[0]['baseline']) == pytest.approx(100)
    assert float(rows[0]['RVWNet (ours)']) == pytest.approx(0)
    assert float(rows[0]['delta_miou_pp']) == pytest.approx(-100)
    manifest = json.loads((output / 'run_manifest.json').read_text())
    assert manifest['models']['RVWNet (ours)'] == 'baseline_full_0/labels'
    assert 'baseline_full_0/labels' in (output / 'README.md').read_text()
    comparison = json.loads((output / 'comparison_to_previous.json').read_text())
    assert comparison['original_bins_verified']
    assert comparison['previous_columns']['RVWNet (ours)'] == 'full_0 (supplementary)'
