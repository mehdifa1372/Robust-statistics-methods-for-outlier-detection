"""Compute multivariate forward-search diagnostics by full recomputation."""
from ._fsm_eda import multivariate_eda


def FSMedaeasy(Y, bsb=0, *, init=None, scaled=0, random_state=None):
    """Compute multivariate forward-search diagnostics without plotting.

    This readable implementation recomputes each subset covariance. ``bsb``
    uses zero-based row indices, or zero requests a random full-rank start.
    Nonfinite rows are omitted. ``scaled`` selects raw, determinant-scaled,
    or consistency-scaled Mahalanobis distances.
    """
    return multivariate_eda(Y, bsb, init=init, scaled=scaled,
                            random_state=random_state)
