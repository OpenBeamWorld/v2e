# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0

"""Preserve measured volume across aligned grids with unequal axis counts."""

import numpy as np
import pytest

from openbeam_v2e.reconstruct.volume import resample_occupancy


def test_overlap_of_one_voxel_with_several_destination_cells():
    original = np.zeros((3, 1, 2), bool)
    original[1, 0, 0] = True
    result = resample_occupancy(original, (2, 4, 3))
    expected = np.broadcast_to([1 / 3, 1 / 6, 0], result.shape)
    np.testing.assert_allclose(result, expected, atol=1e-15)


@pytest.mark.parametrize("shape", [(3, 5, 11), (1, 1, 1), (19, 8, 23)])
def test_conservation_with_fractional_cells_and_noncontiguous_input(shape):
    original = np.random.default_rng(718).random((13, 7, 4))[:, ::-1]
    result = resample_occupancy(original, np.array(shape))
    assert result.shape == shape
    assert result.mean() == pytest.approx(original.mean(), rel=1e-14)
    assert original.min() - 1e-14 <= result.min() <= result.max() <= original.max() + 1e-14


def test_unchanged_grid_returns_independent_float_values():
    original = np.ones((3, 1, 2), dtype=bool)
    result = resample_occupancy(original, original.shape)
    result[0, 0, 1] = 0.25
    assert result[0, 0, 1] == 0.25
    assert original.all()


@pytest.mark.parametrize(
    "field",
    [np.zeros((3, 4)), np.zeros((0, 3, 4)), [[[1j]]], [[[np.nan]]], [[[1.1]]], [[[-0.1]]]],
)
def test_reject_invalid_occupancy(field):
    with pytest.raises(ValueError):
        resample_occupancy(field, (1, 1, 1))


@pytest.mark.parametrize("shape", [(2, 3), (0, 1, 2), (2, 3, 1.5), (True, 3, 4), (2**63, 1, 1)])
def test_reject_invalid_grid(shape):
    with pytest.raises(ValueError):
        resample_occupancy([[[1.0]]], shape)
