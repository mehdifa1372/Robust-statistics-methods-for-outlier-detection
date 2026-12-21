"""Check and prepare response and predictor data for regression."""

from ._input_checks import _design, _matrix, _response


def chkinputR(y, X, *, intercept=True, nocheck=False):
    """Return cleaned ``(y, X, n, p)`` for regression.

    Incomplete observations are dropped together. An intercept is added by
    default, and redundant constant predictors are removed. Set
    ``nocheck=True`` to skip cleaning and rank checks.
    """
    if nocheck:
        y, X = _response(y), _matrix(X)
        if y.size != X.shape[0]:
            raise ValueError("X and y must contain the same number of observations")
        return y, X, *X.shape
    return _design(y, X, bool(intercept), True)
