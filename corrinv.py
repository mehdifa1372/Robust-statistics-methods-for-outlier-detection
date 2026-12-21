"""Evaluate quantiles of the sample correlation coefficient."""
import numpy as np

from ._corr_distribution import inputs, quantile_scalar


def corrinv(p, rho, n):
    """Return sample-correlation quantiles for probabilities ``p``.

    ``p``, population correlations ``rho``, and sample sizes ``n`` follow
    NumPy broadcasting rules. Probabilities must lie in the closed unit interval.
    """
    probabilities, correlations, sizes = inputs(p, rho, n, "p")
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("p must lie between 0 and 1")
    result = np.empty(probabilities.shape, dtype=float)
    for idx in np.ndindex(probabilities.shape):
        result[idx] = quantile_scalar(float(probabilities[idx]),
                                      float(correlations[idx]), float(sizes[idx]))
    return result.item() if result.ndim == 0 else result
