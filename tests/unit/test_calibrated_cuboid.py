# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Verify calibrated cuboid dimensions, view disagreement and degenerate inputs."""
import unittest

import numpy as np

from openbeam_v2e.reconstruct.cuboid import check_source_fit, fit_cuboid


def source_view(camera_position, points):
    eye = np.array(camera_position, dtype=float)
    forward = np.array([0., 0., 1.]) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.array([right, down, forward])
    intrinsics = np.array([[380., 0., 320.], [0., 380., 240.], [0., 0., 1.]])
    projection = intrinsics @ np.column_stack((rotation, -rotation @ eye))
    image = np.column_stack((points, np.ones(4))) @ projection.T
    pixels = image[:, :2] / image[:, 2, None]
    return {"projection": projection.tolist(), "corners_px": pixels.tolist()}


class CalibratedCuboidTests(unittest.TestCase):
    def setUp(self):
        self.training = source_view([8., -9., 7.],
                                    [[0, 0, 0], [3, 0, 0], [0, 1, 0], [0, 0, 4]])
        self.validation = source_view([-2., 3., 10.],
                                      [[3, 1, 4], [3, 0, 4], [0, 1, 4], [3, 1, 0]])

    def test_independent_corner_and_orientation(self):
        result = fit_cuboid(self.training, self.validation, 0.018)
        np.testing.assert_allclose(result["size_m"], [0.054, 0.018, 0.072], atol=1e-10)
        np.testing.assert_allclose(result["validation_side_relative_errors"], 0., atol=1e-12)
        self.assertAlmostEqual(result["training_angle_deg"], 90.)
        self.assertAlmostEqual(result["validation_vertical_error_px"], 0.)

    def test_wrong_second_view_is_visible(self):
        self.validation["corners_px"][3][0] += 20.
        result = fit_cuboid(self.training, self.validation, 0.018)
        self.assertAlmostEqual(result["validation_vertical_error_px"], 20.)
        np.testing.assert_allclose(result["size_m"], [0.054, 0.018, 0.072])

    def test_source_acceptance_requires_camera_and_geometric_agreement(self):
        fit = fit_cuboid(self.training, self.validation, 0.018)
        self.assertTrue(check_source_fit(fit, .7, .4)["accepted"])
        self.assertEqual(check_source_fit(fit, .7, None)["failed_checks"], ["validation_camera_calibration"])
        self.validation["corners_px"][3][0] += 20.
        disagreement = fit_cuboid(self.training, self.validation, 0.018)
        self.assertEqual(check_source_fit(disagreement, .7, .4)["failed_checks"], ["validation_vertical_alignment"])

    def test_unusable_camera_and_scale(self):
        with self.assertRaisesRegex(ValueError, "board_pitch"):
            fit_cuboid(self.training, self.validation, 0.)
        self.training["projection"] = [[0.] * 4 for _ in range(3)]
        with self.assertRaisesRegex(ValueError, "singular"):
            fit_cuboid(self.training, self.validation, 0.018)


if __name__ == "__main__":
    unittest.main()
