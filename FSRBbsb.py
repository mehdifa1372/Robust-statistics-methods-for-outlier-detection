"""Return subset transitions and memberships from Bayesian regression search."""

from .FSRBmdr import FSRBmdr


def FSRBbsb(y, X, beta0=None, R=None, tau0=1e-6, n0=1, *, bsb=None,
            init=None, intercept=True, bsbsteps=None):
    """Return ``(Un, BB)`` from Bayesian regression forward search.

    ``bsb`` and returned row indices use zero-based Python indexing.
    """
    path = FSRBmdr(y, X, beta0, R, tau0, n0, bsb=bsb, init=init,
                   intercept=intercept, bsbsteps=bsbsteps)
    return path.Un, path.BB
