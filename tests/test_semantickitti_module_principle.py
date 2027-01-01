import numpy as np

from tools.create_semantickitti_module_principle import (
    CLASS_IDS,
    project_semantic_labels,
)
from tools.visualize_semantickitti_frame import (
    _BEAM_HEIGHTS,
    _BEAM_INCLINATION,
    project_points,
)


def test_project_semantic_labels_uses_nearest_point_on_collisions():
    beam = 30
    pitch = _BEAM_INCLINATION[beam]
    points = np.array([
        [10.0, 0.0, _BEAM_HEIGHTS[beam] - np.tan(pitch) * 10.0, 1.0],
        [2.0, 0.0, _BEAM_HEIGHTS[beam] - np.tan(pitch) * 2.0, 1.0],
    ], dtype=np.float32)
    labels = np.array([CLASS_IDS['building'], CLASS_IDS['road']], dtype=np.int64)

    projected = project_semantic_labels(points, labels, height=64, width=1024)
    rows, cols = project_points(points)
    assert rows[0] == rows[1]
    assert cols[0] == cols[1]
    assert projected[rows[0], cols[0]] == CLASS_IDS['road']
