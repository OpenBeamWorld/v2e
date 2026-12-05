# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0

"""Measure a known colored region where only its overhead outline is complete."""

import numpy as np
import pytest

from openbeam_v2e.reconstruct.clipped_height import measure_clipped_height
from openbeam_v2e.reconstruct.geom import Camera, Intrinsics, look_at


def observation(position, target, cy, top=0.49):
    camera = Camera(Intrinsics(180, 120, 220, 90, cy), look_at(position, target), position)
    v, u = np.indices((camera.height, camera.width))
    rays = camera.rays(np.stack((u, v), axis=-1))
    lower = np.array([-0.08, -0.08, 0.32])
    upper = np.array([0.08, 0.08, top])
    with np.errstate(divide="ignore"):
        first = (lower - position) / rays
        second = (upper - position) / rays
    near = np.minimum(first, second).max(axis=2)
    far = np.maximum(first, second).min(axis=2)
    return camera, (near <= far) & (near > 0)


def views():
    overhead = observation([0, 0, 1.5], [0, 0, 0], 60)
    sides = [
        observation([0.98, 0, 0.2], [0, 0, 0.2], 52),
        observation([0, 0.98, 0.2], [0, 0, 0.2], 52),
    ]
    return overhead, sides, np.linspace(0.3, 0.52, 221)


def test_repeated_visible_limit_below_hidden_top():
    top, sides, heights = views()
    result = measure_clipped_height(top, sides, heights, margin_px=1)
    # Top image row intersects the nearest face at this height.
    height_at_border = 0.20 + 52 * (0.98 - 0.08) / 220
    assert result["minimum_visible_height_m"] == pytest.approx(height_at_border, abs=0.01)
    assert result["minimum_visible_height_m"] < 0.49
    assert result["relative_spread"] < 0.01
    assert result["max_sampling_step_m"] == pytest.approx(0.001)
    for pair in result["pairs"]:
        reverse = pair["side_to_overhead"]
        assert reverse["observed"] / reverse["rays"] >= 0.98
        assert reverse["above_crop"] == 0


def test_inconsistent_camera_boundaries_abstain():
    top, sides, heights = views()
    sides[0] = observation([0.98, 0, 0.2], [0, 0, 0.2], 62)
    with pytest.raises(ValueError, match="five percent"):
        measure_clipped_height(top, sides, heights, margin_px=1)


def test_unsupported_overhead_footprint_abstains():
    (camera, mask), sides, heights = views()
    with pytest.raises(ValueError, match="interior rays"):
        measure_clipped_height((camera, np.roll(mask, 52, axis=1)), sides, heights)


def test_repeated_camera_cannot_supply_independent_support():
    top, (first, _), heights = views()
    with pytest.raises(ValueError, match="angular baseline"):
        measure_clipped_height(top, [first, first], heights)


def test_lateral_crop_is_unusable():
    top, sides, heights = views()
    sides[0][1][12, 0] = True
    with pytest.raises(ValueError, match="only at the top"):
        measure_clipped_height(top, sides, heights)


@pytest.mark.parametrize("heights", [[0, 0.1, np.inf], [0, 0.1, 0.1], [-0.1, 0, 0.1], []])
def test_unusable_search_grid(heights):
    top, sides, _ = views()
    with pytest.raises(ValueError, match="[Hh]eights"):
        measure_clipped_height(top, sides, heights)
