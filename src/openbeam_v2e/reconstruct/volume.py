# SPDX-FileCopyrightText: 2026 OpenBeam, LLC
# SPDX-License-Identifier: Apache-2.0
"""Convert occupied volume fractions between aligned grids."""

from collections.abc import Sequence
from math import prod

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import csr_matrix


def _axis_fractions(source: int, target: int) -> csr_matrix:
    # On a line of length source * target, every cell boundary is an
    # integer. Consecutive boundaries enclose exactly one shared interval.
    boundaries = np.union1d(
        np.arange(source + 1, dtype=np.int64) * target,
        np.arange(target + 1, dtype=np.int64) * source,
    )
    start = boundaries[:-1]
    fraction = np.diff(boundaries) / source
    return csr_matrix(
        (fraction, (start // source, start // target)), shape=(target, source)
    )


def resample_occupancy(occupancy: ArrayLike, shape: Sequence[int]) -> np.ndarray:
    """Return mean occupied fractions on a regular grid with the same XYZ bounds.

    Each source voxel is uniformly filled to the supplied fraction in [0, 1].
    Axis lengths and input/output cell counts may differ. Exact overlap lengths
    preserve total occupied volume up to floating-point roundoff. Downstream
    binarization or moving the grid origin requires a fresh volume check.
    """
    field = np.asarray(occupancy)
    if field.ndim != 3 or not field.size or field.dtype.kind not in "buif":
        raise ValueError("occupancy must be a nonempty three-dimensional array of real values")
    if not np.isfinite(field).all() or field.min() < 0 or field.max() > 1:
        raise ValueError("occupied fractions must be finite and between 0 and 1")
    size = tuple(shape)
    if len(size) != 3 or any(
        isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 1
        for n in size
    ):
        raise ValueError("shape must contain three positive integer cell counts")
    size = tuple(map(int, size))
    if prod(size) > np.iinfo(np.intp).max // np.dtype(float).itemsize:
        raise ValueError("output grid is too large")
    if any(n * m > np.iinfo(np.int64).max for n, m in zip(field.shape, size)):
        raise ValueError("grids exceed the integer coordinate range")

    if field.shape == size:
        return field.astype(float, copy=True)
    # Shrink axes first to bound intermediate array sizes.
    for axis in sorted(range(3), key=lambda k: size[k] / field.shape[k]):
        source, target = field.shape[axis], size[axis]
        if source == target:
            continue
        values = np.moveaxis(field, axis, 0)
        averaged = _axis_fractions(source, target) @ values.reshape(source, -1)
        resized = averaged.reshape((target,) + values.shape[1:])
        field = np.moveaxis(resized, 0, axis)
    return np.clip(field, 0.0, 1.0, out=field)
