"""Log normalizing constant of the von Mises–Fisher distribution."""
import numpy as np
from scipy.special import gammaln, ive


def vMFlogC(kappa, p):
    """Return ``log(C_p(kappa))`` for data on the unit sphere in R**p.

    ``kappa`` may be a scalar or array of nonnegative concentrations. The
    scaled modified Bessel function is used to avoid overflow at large values.
    """
    values = np.asarray(kappa, dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("kappa must contain finite nonnegative values")
    if isinstance(p, (bool, np.bool_)) or not np.isscalar(p) or int(p) != p or p < 2:
        raise ValueError("p must be an integer >= 2")
    p = int(p)
    result = np.empty_like(values)
    positive = values > 0
    if np.any(positive):
        k = values[positive]
        order = p / 2 - 1
        scaled = ive(order, k)
        result[positive] = order * np.log(k) - (p / 2) * np.log(2 * np.pi) - np.log(scaled) - k
    if np.any(~positive):
        result[~positive] = gammaln(p / 2) - np.log(2) - (p / 2) * np.log(np.pi)
    return float(result) if result.ndim == 0 else result
