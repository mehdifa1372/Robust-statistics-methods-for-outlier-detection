"""Compute confidence or prediction intervals for linear regression values."""
import numpy as np
from scipy.stats import f, t


def predci(X, beta, Sigma, mse, dfe, alpha, sim, pred, hasintercept):
    """Return fitted values and pointwise or simultaneous intervals.

    Parameters match the FSDA routine. ``alpha`` is the tail probability,
    so ``alpha=0.05`` gives 95% intervals. ``sim`` selects simultaneous
    bands, ``pred`` includes new-observation error, and ``hasintercept``
    controls the simultaneous prediction correction when no constant is in
    the model.
    """
    design = np.asarray(X, dtype=float)
    coefficients = np.asarray(beta, dtype=float).reshape(-1)
    covariance = np.asarray(Sigma, dtype=float)
    if design.ndim != 2 or design.shape[0] == 0 or design.shape[1] != coefficients.size:
        raise ValueError("X must be a nonempty matrix with one column per coefficient")
    if covariance.shape != (coefficients.size, coefficients.size):
        raise ValueError("Sigma must be square and match the coefficient count")
    if (not np.isfinite(design).all() or not np.isfinite(coefficients).all()
            or not np.isfinite(covariance).all()):
        raise ValueError("X, beta, and Sigma must contain only finite values")
    if not np.allclose(covariance, covariance.T, rtol=1e-10, atol=1e-12):
        raise ValueError("Sigma must be symmetric")
    mse, dfe, alpha = float(mse), float(dfe), float(alpha)
    if not np.isfinite(mse) or mse < 0:
        raise ValueError("mse must be finite and nonnegative")
    if not np.isfinite(dfe) or dfe <= 0:
        raise ValueError("dfe must be finite and positive")
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    if any(not isinstance(value, (bool, np.bool_)) for value in (sim, pred, hasintercept)):
        raise ValueError("sim, pred, and hasintercept must be boolean")

    prediction = design @ coefficients
    variance = np.einsum("ij,jk,ik->i", design, covariance, design)
    if pred:
        variance = variance + mse
    if np.any(variance < -1e-10 * max(1.0, float(np.max(np.abs(variance))))):
        raise ValueError("Sigma produces negative prediction variance")
    variance = np.maximum(variance, 0.0)

    if sim:
        parameter_count = coefficients.size
        if pred and not hasintercept:
            parameter_count += 1
        critical = np.sqrt(parameter_count * f.isf(alpha, parameter_count, dfe))
    else:
        critical = t.isf(alpha / 2, dfe)
    delta = np.sqrt(variance) * critical
    intervals = np.column_stack((prediction - delta, prediction + delta))
    return prediction, intervals
