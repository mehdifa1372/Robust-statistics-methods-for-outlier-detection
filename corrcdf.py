"""Evaluate the sampling cumulative distribution of Pearson's correlation."""
import numpy as np

from ._corr_distribution import cdf_scalar, inputs


def corrcdf(r, rho, n, tail="lower"):
    """Return the lower or upper tail probability for sample correlation ``r``.

    The distribution is for samples of size ``n`` from a bivariate normal
    population with correlation ``rho``. Inputs use NumPy broadcasting rules.
    """
    if not isinstance(tail, str) or tail.lower() not in ("lower", "upper"):
        raise ValueError("tail must be 'lower' or 'upper'")
    values, correlations, sizes = inputs(r, rho, n, "r")
    result = np.empty(values.shape, dtype=float)
    for idx in np.ndindex(values.shape):
        probability = cdf_scalar(float(values[idx]), float(correlations[idx]),
                                 float(sizes[idx]))
        result[idx] = probability if tail.lower() == "lower" else 1.0 - probability
    return result.item() if result.ndim == 0 else result
