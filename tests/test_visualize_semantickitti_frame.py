import numpy as np

from tools.visualize_semantickitti_frame import (
    _BEAM_HEIGHTS,
    _BEAM_INCLINATION,
    project_points,
    rasterize_projection,
)


def test_rasterize_projection_keeps_binary_occupancy_and_mean_value():
    rows = np.array([1, 1, 1, 2])
    cols = np.array([3, 3, 4, 0])
    distances = np.array([2.0, 8.0, 4.0, 10.0])

    distance_image, occupancy = rasterize_projection(
        rows, cols, distances, height=3, width=5)

    expected_occupancy = np.zeros((3, 5), dtype=np.uint8)
    expected_occupancy[1, 3] = 1
    expected_occupancy[1, 4] = 1
    expected_occupancy[2, 0] = 1
    np.testing.assert_array_equal(occupancy, expected_occupancy)
    assert distance_image[1, 3] == np.float32(5.0)
    assert distance_image[1, 4] == np.float32(4.0)
    assert distance_image[2, 0] == np.float32(10.0)
    assert distance_image[0, 0] == 0


def test_rasterize_projection_rejects_out_of_bounds_coordinates():
    with np.testing.assert_raises_regex(ValueError, "outside"):
        rasterize_projection(
            np.array([3]), np.array([0]), np.array([0.5]), height=3, width=5)


def test_project_points_chunking_matches_full_beam_search():
    rng = np.random.default_rng(7)
    points = np.empty((257, 4), dtype=np.float32)
    points[:, :3] = rng.normal(size=(257, 3)).astype(np.float32)
    points[:, 0:2] *= 30.0
    points[:, 2] *= 2.0
    points[:, 3] = 1.0

    expected_pitch = np.arctan2(
        _BEAM_HEIGHTS[None, :] - points[:, 2, None],
        np.linalg.norm(points[:, :2], axis=1)[:, None])
    expected_rows = np.argmin(
        np.abs(_BEAM_INCLINATION[None, :] - expected_pitch), axis=1)
    expected_cols = np.rint(
        1024 - 0.5 - (np.arctan2(points[:, 1], points[:, 0]) + np.pi)
        / (2.0 * np.pi) * 1024)
    expected_cols = np.clip(expected_cols, 0, 1023).astype(np.int64)

    rows, cols = project_points(points)
    np.testing.assert_array_equal(rows, expected_rows)
    np.testing.assert_array_equal(cols, expected_cols)
