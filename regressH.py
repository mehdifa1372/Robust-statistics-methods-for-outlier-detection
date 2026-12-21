"""Fit a linear model with a parametric heteroskedastic variance function."""
from ._common import Result
from .regressHart import regressHart
from .regressHhar import regressHhar


def regressH(y, X, Z, *, typeH="art", **kwargs):
    """Fit a regression model with ART or Harvey variance structure.

    Parameters
    ----------
    y, X, Z : array_like
        Response, mean predictors, and variance predictors accepted by the
        selected estimator.
    typeH : {"art", "har"}, default="art"
        Use the additive ART variance model or the Harvey log-linear model.
    **kwargs
        Estimator options such as ``intercept``, ``initialbeta``,
        ``initialgamma``, ``maxiter``, ``tol``, and ``test``.

    Returns
    -------
    Result
        Estimates and diagnostics from the selected variance model.
    """
    if not isinstance(typeH, str):
        raise ValueError("typeH must be 'art' or 'har'")
    kind = typeH.strip().lower()
    if kind == "art":
        return regressHart(y, X, Z, **kwargs)
    if kind == "har":
        return regressHhar(y, X, Z, **kwargs)
    raise ValueError("typeH must be 'art' or 'har'")
