# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Pinhole projections with known dimensions and arbitrary grid pitch."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from openbeam_v2e.reconstruct.marked_sheet import measure_marked_sheet


def projections(position=(0.1, 0.15, 1.4), slope=0.0):
    camera = np.array([[842, 0, 610], [0, 842, 362], [0, 0, 1]])
    x, y, z = Rotation.from_euler("xyz", [0.8, 0.5, 0.1]).as_matrix()
    ground = camera @ np.column_stack((x * 0.02, y * 0.015, [-0.2, 0.23, 1.8]))
    sheet = camera @ np.column_stack((x * 0.042, (z + slope * x) * 0.03, position))
    return ground, sheet


def measure(ground, sheet, bounds=(-1, -2, 6, 9)):
    return measure_marked_sheet(
        ground, sheet, principal_px=(610, 362), bounds=bounds
    )


def test_unequal_marker_spacing_and_full_outline_in_two_sightlines():
    first = measure(*projections())
    ground, sheet = projections((0.46, -0.5, 0.8))
    second = measure(-ground * 4.3, sheet * 0.6)
    assert abs(first.obliquity_deg - second.obliquity_deg) > 5
    for view in (first, second):
        assert view.focal_px == pytest.approx(842)
        assert view.pitch_ratio == pytest.approx(1.4)
        assert view.width_over_height == pytest.approx(7 * 0.042 / (11 * 0.03))
        assert view.vertical_error_deg < 1e-8
        assert view.axis_error_deg < 1e-8


def test_sheared_sheet_reports_evidence_against_a_rectangular_rest_shape():
    measurement = measure(*projections(slope=0.5))
    assert measurement.axis_error_deg == pytest.approx(26.5651, abs=0.001)
    assert measurement.vertical_error_deg == pytest.approx(26.5651, abs=0.001)


@pytest.mark.parametrize(
    "ground",
    [np.eye(3), np.ones((3, 3)), np.full((3, 3), np.nan), np.eye(2),
     [[1, 0, 0], [0, 1, 0], [1, 1, 1]]],
)
def test_uncalibratable_support(ground):
    _, sheet = projections()
    with pytest.raises(ValueError):
        measure(ground, sheet)


def test_camera_plane_intersection_and_invalid_outline():
    ground, sheet = projections()
    with pytest.raises(ValueError, match="camera plane"):
        measure(ground, sheet, bounds=(-1e5, 0, 1e5, 10))
    with pytest.raises(ValueError, match="bounds"):
        measure(ground, sheet, bounds=(2, 0, 2, 10))
