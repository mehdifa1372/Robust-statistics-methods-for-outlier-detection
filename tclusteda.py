"""Compare trimmed clustering fits across several trimming levels."""

import numpy as np

from ._common import Result
from .tclust import tclust


def tclusteda(Y, k, alpha=(0.1, 0.05, 0.0), restrfactor=12.0, *,
              nsamp=100, mixt=0, equalweights=False, max_iter=100,
              tol=1e-7, random_state=None):
    """Fit ``tclust`` over a decreasing sequence of trimming proportions.

    Returns the individual fits together with their objective values,
    assignments, and outlier indices. No figures are produced.
    """
    levels = np.asarray(alpha, dtype=float).reshape(-1)
    if levels.size == 0 or not np.isfinite(levels).all() or np.any((levels < 0) | (levels > 0.5)):
        raise ValueError("alpha must contain values in [0, 0.5]")
    levels = np.unique(levels)[::-1]
    fits = tuple(tclust(Y, k, float(level), restrfactor, nsamp=nsamp,
                        mixt=mixt, equalweights=equalweights,
                        max_iter=max_iter, tol=tol, random_state=random_state)
                 for level in levels)
    return Result(
        method="tclusteda",
        alpha=levels,
        fits=fits,
        objective=np.asarray([fit.obj for fit in fits]),
        idx=tuple(fit.idx.copy() for fit in fits),
        outliers=tuple(fit.outliers.copy() for fit in fits),
        sizes=tuple(fit.sizes.copy() for fit in fits),
    )
