"""Return the sorted unique values in one vector that are absent from another."""
import numpy as np


def setdiffFS(a, b):
    """Return sorted unique elements of ``a`` that do not occur in ``b``."""
    a = np.asarray(a)
    b = np.asarray(b)
    if a.ndim > 1 or b.ndim > 1:
        raise ValueError("a and b must be vectors")
    if not np.issubdtype(a.dtype, np.integer) or not np.issubdtype(b.dtype, np.integer):
        raise ValueError("a and b must contain integers")
    return np.setdiff1d(a, b, assume_unique=False)
