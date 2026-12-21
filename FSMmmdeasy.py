"""Compute minimum Mahalanobis distance paths in a multivariate search."""

from .FSMmmd import FSMmmd


def FSMmmdeasy(Y, bsb, *, init=None):
    """Return minimum-distance paths using the ``FSMmmd`` input conventions."""
    return FSMmmd(Y, bsb, init=init)
