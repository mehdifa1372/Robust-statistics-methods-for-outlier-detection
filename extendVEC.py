"""Insert values at selected positions to extend a numeric vector."""

import numpy as np


def extendVEC(x, index, value):
    """Return ``x`` with ``value`` inserted at each sorted position in ``index``.

    Positions use Python's zero-based convention and are applied in ascending
    order to the vector as it grows. A position beyond the current end pads
    the tail with copies of ``value`` through that position. A one-dimensional
    input stays one-dimensional; row and column vectors retain their shape.
    """
    vector = np.asarray(x)
    if vector.ndim == 0:
        vector = vector.reshape(1)
    if vector.ndim > 2 or (vector.ndim == 2 and min(vector.shape) != 1):
        raise ValueError("x must be a numeric vector")
    if not np.issubdtype(vector.dtype, np.number):
        raise TypeError("x must contain numeric values")
    if vector.size == 0:
        raise ValueError("x must not be empty")

    positions = np.asarray(index)
    if positions.ndim == 0:
        positions = positions.reshape(1)
    if positions.ndim > 2 or (positions.ndim == 2 and min(positions.shape) != 1):
        raise ValueError("index must be a numeric vector")
    if positions.size == 0 or not np.issubdtype(positions.dtype, np.number):
        raise ValueError("index must be a nonempty numeric vector of integers")
    positions = positions.astype(float).reshape(-1)
    if not np.isfinite(positions).all() or np.any(positions != np.floor(positions)) or np.any(positions < 0):
        raise ValueError("index values must be nonnegative integers")
    positions = np.sort(positions.astype(np.int64))

    scalar = np.asarray(value)
    if scalar.ndim != 0 or not np.issubdtype(scalar.dtype, np.number):
        raise ValueError("value must be a numeric scalar")
    dtype = np.result_type(vector.dtype, scalar.dtype)
    extended = vector.reshape(-1).astype(dtype, copy=True)
    scalar_value = np.asarray(value, dtype=dtype).item()
    for position in positions:
        if position > extended.size:
            padding = np.full(position - extended.size + 1, scalar_value, dtype=dtype)
            extended = np.concatenate((extended, padding))
        else:
            extended = np.insert(extended, position, scalar_value)

    if vector.ndim == 2 and vector.shape[0] == 1:
        return extended.reshape(1, -1)
    if vector.ndim == 2 and vector.shape[1] == 1:
        return extended.reshape(-1, 1)
    return extended
