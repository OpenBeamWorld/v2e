# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
from itertools import product
import numpy as np
import pytest

from openbeam_v2e.reconstruct.block_outline import verify_cube_shape

cv2 = pytest.importorskip('cv2')


def _views():
    cube = np.array(list(product((-.5, .5), repeat=3)))
    intrinsics = np.array([[420., 0, 200], [0, 420., 150], [0, 0, 1]])
    images = []
    for rot in [[.74, .56, .03], [.25, .28, .05], [.69, .43, .43]]:
        pixels = cv2.projectPoints(cube, np.array(rot), np.array([0., 0., 4.3]), intrinsics, None)[0]
        mask = cv2.convexHull(np.rint(pixels).astype(np.int32))
        image = np.full((300, 400, 3), 235, dtype=np.uint8)
        cv2.fillConvexPoly(image, mask, (40, 20, 72))
        images.append(image)
    return images


def test_focal_estimate_and_cube_shape_transfer_to_an_independent_camera():
    fit = verify_cube_shape(_views(), [[0, 0, 0]], [[.5, .5, .28]])
    assert fit["accepted"] and fit["held_view_separation_deg"] >= 10
    assert min(fit["projections"]) > .98
    assert fit["focal_image_width_ratio"] == pytest.approx(420 / 400, abs=.08)
    np.testing.assert_allclose(fit["rgb"], np.array([40, 20, 72]) / 255)
    assert not verify_cube_shape(_views(), [[7, 1, 3]], [[.042]*3])["accepted"]


def test_repeated_or_inconsistent_held_photos_do_not_validate_shape():
    photos = _views()
    for replacement in [photos[0], cv2.resize(photos[1], (277, 300))]:
        result = verify_cube_shape([photos[0], replacement, photos[2]], [[0, 0, 0]], [[.5, .5, .28]])
        assert not result["accepted"]


def test_unclear_or_cropped_contours_rejected():
    photos = _views()
    photos[1][10:45, 20:65] = 0
    with pytest.raises(ValueError, match="isolated"):
        verify_cube_shape(photos, [[0, 0, 0]], [[.5]*3])
    photos = _views()
    photos[1] = photos[1][:, 180:]
    with pytest.raises(ValueError, match="border"):
        verify_cube_shape(photos, [[0, 0, 0]], [[.5]*3])
