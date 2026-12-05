# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import numpy as np
import pytest

from openbeam_v2e.perception.registry import create
from openbeam_v2e.perception.interfaces import CalibrationInputs
from openbeam_v2e.reconstruct.clip_config import ReconstructionConfig
from openbeam_v2e.reconstruct.geom import Camera, Intrinsics, look_at
from openbeam_v2e.reconstruct.pipeline import _calibrate

cv2 = pytest.importorskip("cv2")


def photographed_board(centre, pitch=.032, ground=.12):
    intrinsics = Intrinsics(720, 560, 610., 360., 280.)
    source = Camera(intrinsics, look_at(centre, [0., 0., ground]), np.array(centre))
    image = np.full((560, 720, 3), 224, np.uint8)
    for x in range(10):
        for y in range(9):
            if (x + y) % 2 or (x, y) in ((4, 4), (3, 5)):
                continue
            corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
            xy = (corners + [x-5, y-4.5]) * pitch
            uv, _ = source.project(np.column_stack([xy, np.full(4, ground)]))
            cv2.fillConvexPoly(image, np.rint(uv * 16).astype(np.int32), (28, 28, 28), shift=4)
    return source, image


@pytest.mark.parametrize("centre", [[.27, -.38, .56], [-.35, .24, .49]])
def test_metric_board_axes_match_across_opposite_source_views(centre):
    truth, image = photographed_board(centre)
    config = ReconstructionConfig.parse({"ground_z": .12, "camera": {"calibration": {
        "model": "opencv.checkerboard", "params": {"square_m": .032},
    }}})
    video = SimpleNamespace(size=(720, 560), read=lambda frame: image)
    result, provenance = _calibrate(config, video, 0, None, [])
    assert result.method == "opencv.checkerboard"
    assert provenance[0].params["square_m"] == .032
    np.testing.assert_allclose(result.camera.centre, centre, atol=.018)
    assert result.camera.intrinsics.f == pytest.approx(610., rel=.035)
    unseen = np.array([[.023, .05, .20], [-.11, -.04, .22]])
    assert np.max(abs(result.camera.project(unseen)[0] - truth.project(unseen)[0])) < 2.5


def test_known_intrinsics_and_occlusion():
    truth, image = photographed_board([-.22, -.36, .58])
    model = create("camera_calibration", "opencv.checkerboard", square_m=.032)
    ignore = np.zeros(image.shape[:2], bool)
    ignore[255:275, 335:365] = True
    inputs = CalibrationInputs(720, 560, image=image, ground_z=.12,
                               intrinsics=truth.intrinsics, exclude_mask=ignore)
    result = model.calibrate(inputs)
    np.testing.assert_allclose(result.camera.centre, truth.centre, atol=.006)
    assert result.camera.intrinsics.f == truth.intrinsics.f


def test_cropped_pattern_uses_visible_borders_to_fix_the_metric_origin():
    truth, image = photographed_board([-.065, -.445, .56])
    height = 315
    inputs = CalibrationInputs(
        720, height, image=image[:height], ground_z=.12,
        intrinsics=Intrinsics(720, height, 610., 360., 280.),
    )
    strict = create("camera_calibration", "opencv.checkerboard", square_m=.032)
    with pytest.raises(ValueError, match="extent"):
        strict.calibrate(inputs)
    partial = create("camera_calibration", "opencv.checkerboard", square_m=.032,
                     allow_partial=True)
    camera = partial.calibrate(inputs).camera
    np.testing.assert_allclose(camera.centre, truth.centre, atol=.006)
    unseen = np.array([[.02, -.05, .16], [-.03, .06, .22]])
    np.testing.assert_allclose(camera.project(unseen)[0], truth.project(unseen)[0], atol=2)


def test_excluded_edges_cannot_disambiguate_a_shifted_grid():
    truth, image = photographed_board([0., -.445, .56])
    exclude = np.abs(np.indices(image.shape[:2])[0] - 280) > 67
    inputs = CalibrationInputs(720, 560, image=image, intrinsics=truth.intrinsics,
                               ground_z=.12, exclude_mask=exclude)
    partial = create("camera_calibration", "opencv.checkerboard", square_m=.032,
                     allow_partial=True)
    with pytest.raises(ValueError, match="ambiguous"):
        partial.calibrate(inputs)


def test_require_scale_distinct_axes_and_board_evidence():
    for params in ({}, {"square_m": float("nan")}, {"square_m": .02, "columns": 9}):
        with pytest.raises(ValueError):
            create("camera_calibration", "opencv.checkerboard", **params)
    model = create("camera_calibration", "opencv.checkerboard", square_m=.02)
    with pytest.raises(ValueError, match="extent"):
        model.calibrate(CalibrationInputs(320, 240, image=np.full((240, 320, 3), 239, np.uint8)))
