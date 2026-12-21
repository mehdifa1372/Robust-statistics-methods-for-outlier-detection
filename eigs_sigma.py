"""Choose a small positive spectral shift for singular or nearly singular matrices."""
import numpy as np
from scipy.linalg import lu


def eigs_sigma(y, *, verbose=False):
    """Return a nonzero shift when ``y`` is singular or nearly singular.

    The result is zero for a matrix whose LU diagonal is well scaled,
    machine epsilon for a zero LU diagonal, and single-precision epsilon
    when nonzero pivots have a ratio below double-precision epsilon.
    Set ``verbose=True`` to print a short explanation when a shift is used.
    """
    matrix = np.asarray(y, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("y must be a nonempty two-dimensional matrix")
    if not np.isfinite(matrix).all():
        raise ValueError("y must contain only finite values")
    if not isinstance(verbose, (bool, np.bool_)):
        raise ValueError("verbose must be boolean")

    _, lower, upper = lu(matrix)
    pivots = np.diag(upper)
    shift = 0.0
    if np.any(pivots == 0) or np.any(np.diag(lower) == 0):
        shift = np.finfo(float).eps
        if verbose:
            print("A zero LU pivot was found; using a small positive shift.")
    if np.any(pivots != 0) and np.min(np.abs(pivots)) / np.max(np.abs(pivots)) < np.finfo(float).eps:
        shift = np.finfo(np.float32).eps
        if verbose:
            print("LU pivots are near singular; using a larger positive shift.")
    return float(shift)
