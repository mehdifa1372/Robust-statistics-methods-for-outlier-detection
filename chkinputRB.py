"""Check and prepare response and predictors for Bayesian regression."""

from ._input_checks import _design, _matrix, _response


def chkinputRB(y, X, *, intercept=True, nocheck=False):
    """Return cleaned ``(y, X, n, p)`` for Bayesian regression.

    Incomplete observations are dropped together, and an intercept is added
    by default. As in the corresponding input routine, this function does not
    impose full-rank or observation-count checks.
    """
    if nocheck:
        y, X = _response(y), _matrix(X)
        if y.size != X.shape[0]:
            raise ValueError("X and y must contain the same number of observations")
        return y, X, *X.shape
    return _design(y, X, bool(intercept), False, remove_duplicate_constants=False)
