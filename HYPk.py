"""Compute breakdown and efficiency for the hyperbolic tangent estimator."""
from math import isfinite

from ._hyp import calibration


def HYPk(k, p, *, c=4.0):
    """Return breakdown, efficiency, and calibration constants for HYP.

    Parameters follow FSDA's ``HYPk(k, p, 'c', value)`` convention. This
    routine currently supports the regression case ``p=1``.

    Returns ``(bdp, efficiency, A, B, d)``.
    """
    k, p, c = float(k), float(p), float(c)
    if not all(map(isfinite, (k, p, c))):
        raise ValueError("k, p, and c must be finite")
    if not p.is_integer() or p != 1:
        raise NotImplementedError("HYPk currently supports p=1")
    if k <= 1:
        raise ValueError("k must be greater than 1")
    return calibration(c, k)
