"""Robust linear grouping analysis with trimming."""

from ._common import integer
from ._linear_grouping import linear_grouping


def rlga(X, k, alpha=0.05, *, biter=100, niter=10, stand=True,
         random_state=None):
    """Fit orthogonal regression groups after trimming large distances.

    ``alpha`` is the fraction of observations trimmed at each assignment step.
    Output labels are zero-based, with ``-1`` marking trimmed rows. Display and
    parallel controls are omitted.
    """
    biter = integer(biter, "biter")
    return linear_grouping(X, k, alpha=alpha, biter=biter, niter=niter,
                           stand=stand, random_state=random_state, method="rlga")
