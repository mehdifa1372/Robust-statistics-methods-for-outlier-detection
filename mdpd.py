"""Compute the minimum density power divergence for a model density."""
from .mpdp import mpdp


def mdpd(y, alpha, *, densfunc=None, theta=(0, 1), lower=1, upper=float("inf"),
         RelTol=1e-6, AbsTol=1e-12):
    """Evaluate the density power divergence of observations from a density."""
    return mpdp(y, alpha, densfunc=densfunc, theta=theta, lower=lower,
                upper=upper, RelTol=RelTol, AbsTol=AbsTol)
