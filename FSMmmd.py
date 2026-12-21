"""Multivariate Forward Search minimum distance monitoring."""
from typing import NamedTuple
import numpy as np
from ._search_paths import multivariate_path


class MultivariateMonitoring(NamedTuple):
    mmd:np.ndarray
    Un:np.ndarray
    BB:np.ndarray


def FSMmmd(Y,bsb,*,init=None):
    """Return (mmd,Un,BB) from a full-rank ZERO-BASED starting subset.

    mmd columns are [m,minimum UNSQUARED Mahalanobis distance among excluded
    observations]. BB stores member indices/NaN; Un records next size and all
    entrants. Uses full covariance recomputation and stable distance sorting,
    not upstream rank-one update optimizations. No missing-data/signal modes.
    """
    out=multivariate_path(Y,bsb,init)
    return MultivariateMonitoring(out.mmd,out.Un,out.BB)
