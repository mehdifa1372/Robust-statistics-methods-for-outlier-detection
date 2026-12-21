"""Normalize component log likelihoods in a Gaussian mixture E-step."""
import numpy as np
from scipy.special import logsumexp

from ._common import Result


def estepFS(log_lh):
    """Compute mixture log likelihood, posterior probabilities, and row terms.

    Parameters
    ----------
    log_lh : array-like, shape (n, k)
        Log component densities including their mixture weights.

    Returns
    -------
    Result
        ``obj`` is the total log likelihood, ``postprob`` contains row-wise
        component posterior probabilities, and ``logpdf`` contains each row's
        mixture log likelihood contribution.
    """
    values = np.asarray(log_lh, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("log_lh must be a nonempty (n, k) matrix")
    if np.isnan(values).any() or np.isposinf(values).any():
        raise ValueError("log_lh may contain finite values or -inf, but not NaN or +inf")
    logpdf = logsumexp(values, axis=1)
    if np.isneginf(logpdf).any():
        raise ValueError("Each observation must have finite likelihood under at least one component")
    posterior = np.exp(values - logpdf[:, None])
    return Result(obj=float(logpdf.sum()), postprob=posterior, logpdf=logpdf)
