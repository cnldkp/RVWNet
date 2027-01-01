#!/usr/bin/env python3
"""Render one SemanticKITTI frame as a grayscale projection and real occupancy."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np


DEFAULT_DATA_ROOT = Path('data/semantickitti')
DEFAULT_HEIGHT = 64
DEFAULT_WIDTH = 1024

# Beam heights and inclinations used by
# ``point_cloud_to_range_image_KITTI`` in the model preprocessor.
_BEAM_HEIGHTS = np.array([
    0.20966667, 0.2092, 0.2078, 0.2078, 0.2078, 0.20733333, 0.20593333,
    0.20546667, 0.20593333, 0.20546667, 0.20453333, 0.205, 0.2036,
    0.20406667, 0.2036, 0.20313333, 0.20266667, 0.20266667, 0.20173333,
    0.2008, 0.2008, 0.2008, 0.20033333, 0.1994, 0.20033333, 0.19986667,
    0.1994, 0.1994, 0.19893333, 0.19846667, 0.19846667, 0.19846667,
    0.12566667, 0.1252, 0.1252, 0.12473333, 0.12473333, 0.1238,
    0.12333333, 0.1238, 0.12286667, 0.1224, 0.12286667, 0.12146667,
    0.12146667, 0.121, 0.12053333, 0.12053333, 0.12053333, 0.12006667,
    0.12006667, 0.1196, 0.11913333, 0.11866667, 0.1182, 0.1182, 0.1182,
    0.11773333, 0.11726667, 0.11726667, 0.1168, 0.11633333, 0.11633333,
    0.1154], dtype=np.float32)
_BEAM_ZENITH = np.array([
    0.03373091, 0.02740409, 0.02276443, 0.01517224, 0.01004049,
    0.00308099, -0.00155868, -0.00788549, -0.01407172, -0.02103122,
    -0.02609267, -0.032068, -0.03853542, -0.04451074, -0.05020488,
    -0.0565317, -0.06180405, -0.06876355, -0.07361411, -0.08008152,
    -0.08577566, -0.09168069, -0.09793721, -0.10398284, -0.11052055,
    -0.11656618, -0.12219002, -0.12725147, -0.13407038, -0.14067839,
    -0.14510716, -0.15213696, -0.1575499, -0.16711043, -0.17568678,
    -0.18278688, -0.19129293, -0.20247031, -0.21146846, -0.21934183,
    -0.22763699, -0.23536977, -0.24528179, -0.25477201, -0.26510582,
    -0.27326038, -0.28232882, -0.28893683, -0.30004392, -0.30953414,
    -0.31993824, -0.32816311, -0.33723155, -0.34447224, -0.352908,
    -0.36282001, -0.37216965, -0.38292524, -0.39164219, -0.39895318,
    -0.40703745, -0.41835542, -0.42777535, -0.43621111], dtype=np.float32)
_BEAM_INCLINATION = -_BEAM_ZENITH


def rasterize_projection(rows: np.ndarray,
                         cols: np.ndarray,
                         values: np.ndarray,
                         height: int = DEFAULT_HEIGHT,
                         width: int = DEFAULT_WIDTH
                         ) -> Tuple[np.ndarray, np.ndarray]:
    """Build a mean-value image and binary occupancy from projected points."""
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    values = np.asarray(values, dtype=np.float32)
    if rows.shape != cols.shape or rows.shape != values.shape:
        raise ValueError('rows, cols, and values must have matching shapes')
    if np.any((rows < 0) | (rows >= height) | (cols < 0) | (cols >= width)):
        raise ValueError('projected coordinates are outside the image bounds')

    flat_indices = rows * width + cols
    value_sums = np.bincount(
        flat_indices, weights=values, minlength=height * width)
    point_counts = np.bincount(flat_indices, minlength=height * width)
    image = np.zeros(height * width, dtype=np.float32)
    occupied = point_counts > 0
    image[occupied] = value_sums[occupied] / point_counts[occupied]
    return image.reshape(height, width), occupied.astype(np.uint8).reshape(
        height, width)


def project_points(points: np.ndarray, width: int = DEFAULT_WIDTH
                   ) -> Tuple[np.ndarray, np.ndarray]:
    """Use the repository's calibrated KITTI beam projection."""
    xyz = np.asarray(points[:, :3], dtype=np.float32)
    xy_norm = np.linalg.norm(xyz[:, :2], axis=1)
    rows = np.empty(xyz.shape[0], dtype=np.int64)
    chunk_size = 16384
    for start in range(0, xyz.shape[0], chunk_size):
        end = min(start + chunk_size, xyz.shape[0])
        pitch = np.arctan2(
            _BEAM_HEIGHTS[None, :] - xyz[start:end, 2, None],
            xy_norm[start:end, None])
        rows[start:end] = np.argmin(
            np.abs(_BEAM_INCLINATION[None, :] - pitch), axis=1)
    azimuth = np.arctan2(xyz[:, 1], xyz[:, 0])
    cols = np.rint(width - 0.5 - (azimuth + np.pi) / (2.0 * np.pi) * width)
    cols = np.clip(cols, 0, width - 1).astype(np.int64)
    return rows.astype(np.int64), cols


def render_frame(frame_path: Path, output_dir: Path, width: int) -> Tuple[Path, Path]:
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    points = np.fromfile(frame_path, dtype=np.float32)
    if points.size == 0 or points.size % 4:
        raise ValueError(f'{frame_path} is empty or does not contain XYZI records')
    points = points.reshape(-1, 4)
    rows, cols = project_points(points, width=width)
    distances = np.linalg.norm(points[:, :3], axis=1)
    distance, occupancy = rasterize_projection(
        rows, cols, distances, height=DEFAULT_HEIGHT, width=width)

    output_dir.mkdir(parents=True, exist_ok=True)
    projection_path = output_dir / f'{frame_path.stem}_projection.png'
    occupancy_path = output_dir / f'{frame_path.stem}_occupancy_real.png'

    # Keep the grayscale mapping stable across frames: 0 m is black and 100 m
    # is white, matching the fill range used by the repository's range image.
    plt.imsave(projection_path, np.clip(distance / 100.0, 0.0, 1.0),
               cmap='gray', vmin=0.0, vmax=1.0)

    # Keep the occupancy artifact in the model's native raster shape.  An
    # annotated preview would add margins and make the image ratio misleading.
    plt.imsave(occupancy_path, occupancy, cmap='gray', vmin=0, vmax=1)
    return projection_path, occupancy_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT,
                        help='SemanticKITTI dataset root')
    parser.add_argument('--output-dir', type=Path,
                        default=Path('visualizations/kitti08_000000'))
    parser.add_argument('--sequence', default='08')
    parser.add_argument('--frame', default='000000',
                        help='Frame basename without the .bin suffix')
    parser.add_argument('--width', type=int, default=DEFAULT_WIDTH,
                        help='Projection width from the model config (default: 1024)')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame_path = (args.data_root / 'sequences' / args.sequence / 'velodyne' /
                  f'{args.frame}.bin')
    if not frame_path.is_file():
        raise FileNotFoundError(f'KITTI point cloud not found: {frame_path}')
    projection_path, occupancy_path = render_frame(
        frame_path, args.output_dir, width=args.width)
    print(f'Projection image: {projection_path}')
    print(f'Real occupancy: {occupancy_path}')


if __name__ == '__main__':
    main()
