"""Linear grouping analysis using orthogonal regression hyperplanes."""

from ._common import integer
from ._linear_grouping import linear_grouping


def lga(X, k, *, biter=100, niter=10, stand=True, random_state=None):
    """Cluster observations around ``k`` fitted hyperplanes.

    Each start fits hyperplanes to disjoint elementary subsets, alternates
    nearest-plane assignment and orthogonal regression, and retains the
    solution with the lowest residual orthogonal sum of squares. Labels are
    zero-based. Display and parallel controls are omitted.
    """
    biter = integer(biter, "biter")
    return linear_grouping(X, k, alpha=0.0, biter=biter, niter=niter,
                           stand=stand, random_state=random_state, method="lga")
