"""Compute multivariate forward-search distances and covariance diagnostics."""
from ._fsm_eda import multivariate_eda


def FSMeda(Y, bsb=0, *, init=None, scaled=0, random_state=None):
    """Compute the multivariate forward-search diagnostic paths without plots.

    ``bsb`` contains zero-based row indices, or zero requests a random
    full-rank start. Nonfinite rows are omitted. ``scaled`` selects raw,
    determinant-scaled, or consistency-scaled Mahalanobis distances.
    """
    return multivariate_eda(Y, bsb, init=init, scaled=scaled,
                            random_state=random_state)
