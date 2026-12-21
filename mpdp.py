"""Compute minimum density power divergence against a specified density."""
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm


def mpdp(y, alpha, *, densfunc=None, theta=(0, 1), lower=1, upper=np.inf,
         RelTol=1e-6, AbsTol=1e-12):
    """Evaluate the density power divergence of observations from a model.

    For ``alpha=0`` this returns the mean negative log density. For positive
    ``alpha``, it adds the integral of ``f**(1+alpha)`` over ``[lower, upper]``
    to the empirical density term.

    ``densfunc`` should accept ``densfunc(x, *theta)`` and return a density
    value or a vector of values. If omitted, the standard normal density is
    used. Defaults match FSDA, including ``lower=1``.
    """
    values = np.asarray(y, dtype=float)
    if values.ndim == 2 and 1 in values.shape:
        values = values.reshape(-1)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("y must be a nonempty finite vector")
    alpha = float(alpha)
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative")
    if densfunc is None:
        densfunc = norm.pdf
    if not callable(densfunc):
        raise ValueError("densfunc must be callable")
    parameters = np.asarray(theta, dtype=float).reshape(-1)
    if parameters.size == 0 or not np.isfinite(parameters).all():
        raise ValueError("theta must contain one or more finite parameters")
    lower, upper = float(lower), float(upper)
    if np.isnan(lower) or np.isnan(upper) or lower >= upper:
        raise ValueError("Integration bounds must satisfy lower < upper")
    RelTol, AbsTol = float(RelTol), float(AbsTol)
    if not np.isfinite(RelTol) or RelTol < 0 or not np.isfinite(AbsTol) or AbsTol < 0:
        raise ValueError("RelTol and AbsTol must be finite and nonnegative")
    if RelTol == 0 and AbsTol == 0:
        raise ValueError("At least one integration tolerance must be positive")

    def density(x):
        result = np.asarray(densfunc(x, *parameters), dtype=float)
        if not np.isfinite(result).all() or np.any(result < 0):
            raise ValueError("densfunc must return finite nonnegative density values")
        return result

    observed_density = density(values)
    if alpha == 0:
        if np.any(observed_density <= 0):
            return float(np.inf)
        return float(-np.mean(np.log(observed_density)))

    empirical = -(1 + 1 / alpha) * float(np.mean(observed_density**alpha))
    integral, _ = quad(
        lambda x: float(density(x)) ** (1 + alpha), lower, upper,
        epsrel=max(RelTol, 50 * np.finfo(float).eps), epsabs=AbsTol,
    )
    return float(empirical + integral)
