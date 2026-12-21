"""Extract upper-triangular matrix values in column-major order."""
import numpy as np
from ._common import integer


def triu2vec(A, k=0):
    """Return upper-triangle values or their flat indices.

    For a square matrix, return values on or above diagonal ``k`` in
    column-major order. For a nonnegative integer ``A``, return the
    corresponding zero-based column-major flat indices for an ``A`` by
    ``A`` matrix.
    """
    k = integer(k, "k", 0)
    if np.isscalar(A):
        n = integer(A, "A", 0)
        rows, cols = np.triu_indices(n, k=k)
        order = np.lexsort((rows, cols))
        return rows[order] + cols[order] * n
    matrix = np.asarray(A)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("A must be a nonnegative integer or square matrix")
    rows, cols = np.triu_indices(matrix.shape[0], k=k)
    order = np.lexsort((rows, cols))
    return matrix[rows[order], cols[order]]
