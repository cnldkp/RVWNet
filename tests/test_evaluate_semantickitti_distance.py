"""Gold and invariance checks for the distance-stratified re-evaluation."""

import numpy as np
import pytest
import csv
import json
from pathlib import Path
import subprocess
import sys

from tools.evaluate_semantickitti_distance import (
    confusion_by_distance,
    distance_bins,
    discover_frames,
    map_ground_truth,
    metrics_from_confusion,
)


def test_horizontal_distance_and_half_open_boundaries():
    xyz = np.array([[3, 4, 100], [20, 0, 0], [0, -25, 0],
                    [30, 0, 0], [40, 0, 0], [50, 0, 0], [0, 0, 0]])
    np.testing.assert_array_equal(distance_bins(xyz), [0, 1, 2, 3, 4, -1, 0])


def test_nonfinite_coordinates_are_rejected():
    with pytest.raises(ValueError, match='finite'):
        distance_bins(np.array([[np.nan, 0, 0]]))


def test_packed_raw_gt_is_mapped_and_moving_classes_merge():
    raw = np.array([10 + (73 << 16), 252, 255, 0, 52, 99, 259], dtype=np.uint32)
    np.testing.assert_array_equal(map_ground_truth(raw), [0, 0, 7, 19, 19, 19, 4])
    with pytest.raises(ValueError, match='Unknown'):
        map_ground_truth(np.array([9], dtype=np.uint32))


def test_ignore_predictions_on_valid_gt_are_false_negatives():
    gt = np.array([0, 0, 1, 19])
    pred = np.array([0, 19, 0, 1])
    cm = confusion_by_distance(gt, pred, np.array([0, 0, 0, 0]))
    assert cm.shape == (6, 20, 20)  # five bins plus all-distance diagnostic
    assert cm[0].sum() == 3
    assert cm[0, 0, 0] == cm[0, 0, 19] == cm[0, 1, 0] == 1
    metrics = metrics_from_confusion(cm[0])
    np.testing.assert_allclose(metrics['iou'][:2], [1 / 3, 0])
    assert np.isnan(metrics['iou'][2:]).all()
    assert metrics['miou'] == pytest.approx(1 / 6)
    assert metrics['miou_fixed19'] == pytest.approx(1 / 57)
    assert metrics['classes_with_union'] == 2


def test_pooling_and_point_permutation_preserve_confusion():
    gt = np.zeros(10, dtype=np.int64)
    pred = np.array([0] + [1] * 9)
    bins = np.zeros(10, dtype=np.int64)
    cm = confusion_by_distance(gt, pred, bins)
    split = (confusion_by_distance(gt[:1], pred[:1], bins[:1])
             + confusion_by_distance(gt[1:], pred[1:], bins[1:]))
    np.testing.assert_array_equal(cm, split)
    np.testing.assert_array_equal(
        cm, confusion_by_distance(gt[::-1], pred[::-1], bins[::-1]))
    assert metrics_from_confusion(cm[0])['miou'] == pytest.approx(0.05)
    assert cm[-1].sum() == 10


def test_out_of_range_points_remain_in_all_distance_diagnostic():
    cm = confusion_by_distance(np.array([0]), np.array([0]), np.array([-1]))
    assert cm[:5].sum() == 0
    assert cm[-1, 0, 0] == 1


def test_misaligned_and_out_of_range_predictions_fail():
    with pytest.raises(ValueError, match='shape'):
        confusion_by_distance(np.array([0, 1]), np.array([0]), np.array([0, 0]))
    with pytest.raises(ValueError, match='0..19'):
        confusion_by_distance(np.array([0]), np.array([20]), np.array([0]))


def test_frame_discovery_rejects_missing_predictions(tmp_path):
    for folder in ('08/velodyne', '08/labels', 'baseline/labels', 'baseline_full/labeles'):
        (tmp_path / folder).mkdir(parents=True)
    np.zeros((2, 4), dtype='<f4').tofile(tmp_path / '08/velodyne/000000.bin')
    for folder in ('08/labels', 'baseline/labels', 'baseline_full/labeles'):
        np.zeros(2, dtype='<u4').tofile(tmp_path / folder / '000000.label')
    models = {'baseline': 'baseline/labels', 'RVWNet': 'baseline_full/labeles'}
    assert discover_frames(tmp_path, '08', models) == ['000000']
    (tmp_path / 'baseline/labels/000000.label').unlink()
    with pytest.raises(ValueError, match='coverage'):
        discover_frames(tmp_path, '08', models)


def test_cli_pools_two_frames_and_saves_recomputable_artifacts(tmp_path):
    from tools.evaluate_semantickitti_distance import PRIMARY_MODELS

    root = tmp_path / 'data'
    output = tmp_path / 'results'
    folders = ['08/velodyne', '08/labels'] + list(PRIMARY_MODELS.values())
    for folder in folders:
        (root / folder).mkdir(parents=True)
    raw_ids = np.array([10, 11, 15, 18, 20, 30, 31, 32, 40, 44, 48, 49,
                        50, 51, 70, 71, 72, 80, 81], dtype='<u4')
    gt = np.tile(raw_ids, 5)
    points = np.zeros((95, 4), dtype='<f4')
    points[:, 0] = np.repeat([5, 20, 25, 30, 40], 19)
    correct = np.tile(np.arange(19, dtype='<u4'), 5)
    for frame in ('000000', '000001'):
        points.tofile(root / '08/velodyne' / (frame + '.bin'))
        (gt + (7 << 16)).tofile(root / '08/labels' / (frame + '.label'))
        for model, folder in PRIMARY_MODELS.items():
            pred = correct.copy()
            if frame == '000001' and model == 'baseline':
                pred[:] = (pred + 1) % 19
            if frame == '000000' and model == 'RVWNet (ours)':
                pred[::19] = 19
            pred.tofile(root / folder / (frame + '.label'))
    command = [sys.executable, 'tools/evaluate_semantickitti_distance.py',
               '--data-root', str(root), '--output-dir', str(output)]
    subprocess.run(command, check=True, capture_output=True,
                   cwd=str(Path(__file__).resolve().parents[1]))
    with (output / 'summary.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        assert float(row['baseline']) == pytest.approx(100 / 3)
        assert float(row['RVWNet (ours)']) == pytest.approx(100 * 18.5 / 19)
        assert float(row['delta_miou_pp']) == pytest.approx(100 * (18.5 / 19 - 1 / 3))
        assert int(row['RVWNet (ours)_classes_with_union']) == 19
    per_frame = np.load(output / 'per_frame_confusion.npz')
    totals = np.load(output / 'confusion_matrices.npz')
    np.testing.assert_array_equal(per_frame['confusion'].sum(axis=0), totals['confusion'])
    manifest = json.loads((output / 'run_manifest.json').read_text())
    assert manifest['status'] == 'completed'
    assert manifest['frames'] == 2
    assert manifest['training_reproduced'] is False
    with (output / 'input_manifest.csv').open() as handle:
        assert len(list(csv.DictReader(handle))) == 12
    subprocess.run([sys.executable, 'tools/verify_semantickitti_distance.py',
                    '--result-dir', str(output)], check=True, capture_output=True,
                   cwd=str(Path(__file__).resolve().parents[1]))
    verified = json.loads((output / 'verification.json').read_text())
    assert verified['status'] == 'PASS'
    assert verified['selected_frames'] == ['000000', '000001']
    subprocess.run([sys.executable, 'tools/render_semantickitti_distance.py',
                    '--result-dir', str(output)], check=True, capture_output=True,
                   cwd=str(Path(__file__).resolve().parents[1]))
    paragraph = (output / 'table5_paragraph_en.txt').read_text()
    assert 'all 2 frames' in paragraph
    assert 'RVWNet records 97.4% mIoU' in paragraph
    assert 'baseline, 33.3%' in paragraph
    assert '+64.0' in paragraph


def test_git_metadata_is_optional_for_source_archives(tmp_path):
    from tools.evaluate_semantickitti_distance import get_git_metadata

    metadata = get_git_metadata(tmp_path)
    assert metadata['git_head'] is None
    assert metadata['git_dirty_state'] == 'unavailable'


def test_git_metadata_handles_repository_without_commits(tmp_path):
    import shutil
    from tools.evaluate_semantickitti_distance import get_git_metadata

    if shutil.which('git') is None:
        pytest.skip('Git is not installed')
    subprocess.run(['git', 'init', '--quiet', str(tmp_path)], check=True)
    metadata = get_git_metadata(tmp_path)
    assert metadata['git_head'] is None
    assert metadata['git_dirty_state'] == 'clean'
