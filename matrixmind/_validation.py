"""Shared validation helpers for public numerical functions."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def as_float_matrix(value: ArrayLike, *, name: str = "matrix") -> FloatArray:
    """Return a finite, non-empty two-dimensional float array."""
    array = np.asarray(value, dtype=float)
    if array.ndim != 2 or 0 in array.shape:
        raise ValueError(f"{name} must be a non-empty two-dimensional array.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array


def as_float_vector(value: ArrayLike, *, name: str = "vector") -> FloatArray:
    """Return a finite, non-empty one-dimensional float array."""
    array = np.asarray(value, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array
