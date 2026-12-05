# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
import itertools

import numpy as np
import pytest
from openbeam_v2e.reconstruct.cuboid_comparison import compare_supported_cuboids


def boxes_and_views():
    cv2 = pytest.importorskip("cv2")
    corners = np.array(list(itertools.product((-0.1, 0.1), (-0.06, 0.06), (0, 0.24))))
    original = corners.copy()
    original[:, 2] *= 0.35
    original[:, 0] += 0.02
    views = []
    for name, eye in (("left", [-0.9, -0.8, 0.5]), ("right", [0.9, -0.8, 0.4])):
        eye = np.asarray(eye)
        forward = np.array([0.0, 0.0, 0.12]) - eye
        forward /= np.linalg.norm(forward)
        side = np.cross(forward, [0, 0, 1])
        side /= np.linalg.norm(side)
        rotation = np.vstack([side, np.cross(side, forward), forward])
        projection = np.array(
            [[450, 0, 320], [0, 450, 240], [0, 0, 1.0]]
        ) @ np.column_stack([rotation, -rotation @ eye])
        uv = corners @ projection[:, :3].T + projection[:, 3]
        contour = cv2.convexHull(
            (uv[:, :2] / uv[:, 2, None]).astype(np.float32)
        ).reshape(-1, 2)
        views.append(
            {
                "id": name,
                "frame_id": 1,
                "held_frame_id": 2,
                "projection": projection,
                "outline_px": contour,
                "held_outline_px": contour + [0.15, -0.1],
            }
        )
    return original, corners, views


def test_compare_deployed_boxes_with_temporal_noise():
    prior, candidate, views = boxes_and_views()
    result = compare_supported_cuboids(prior, candidate, views)
    assert result["accepted"]
    assert all(
        q["candidate_iou"] > 0.95 and q["candidate_edge_mae_px"] < 0.3
        for q in result["views"]
    )
    assert not compare_supported_cuboids(candidate, candidate, views)["accepted"]
    views[1]["held_outline_px"] = views[1]["outline_px"] + [14, -12]
    assert not compare_supported_cuboids(prior, candidate, views)["accepted"]


def test_rejects_shared_camera_or_frame():
    prior, candidate, views = boxes_and_views()
    views[0]["frame_id"] = views[0]["held_frame_id"]
    with pytest.raises(ValueError, match="different source frames"):
        compare_supported_cuboids(prior, candidate, views)
    views[0]["frame_id"] = 0
    views[1]["projection"] = views[0]["projection"]
    with pytest.raises(ValueError, match="locations"):
        compare_supported_cuboids(prior, candidate, views)
