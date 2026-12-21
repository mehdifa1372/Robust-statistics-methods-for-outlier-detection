"""Estimate Tukey's biweight M-scale from fixed residuals or distances."""
import numpy as np

from .TBrho import TBrho
from ._common import ConvergenceWarning


def minscale(u, c, kc, initialsc=None, tol=1e-7, maxiter=200):
    """Iteratively solve the Tukey biweight scale equation.

    Parameters
    ----------
    u : array_like
        Finite residuals or nonnegative radial distances.
    c : float
        Positive Tukey biweight tuning constant.
    kc : float
        Target mean loss, strictly between zero and ``c**2 / 6``.
    initialsc : float, optional
        Positive starting scale. Defaults to ``median(abs(u)) / 0.6745``.
    tol : float, default=1e-7
        Relative convergence tolerance.
    maxiter : int, default=200
        Maximum number of scale updates.

    Returns
    -------
    float
        Estimated scale. An exact zero vector returns zero.
    """
    values = np.asarray(u, dtype=float)
    if values.size == 0 or values.ndim > 2 or not np.isfinite(values).all():
        raise ValueError("u must be a nonempty finite numeric array")
    values = values.reshape(-1)
    c, kc, tol = float(c), float(kc), float(tol)
    if not np.isfinite(c) or c <= 0:
        raise ValueError("c must be finite and positive")
    if not np.isfinite(kc) or not 0 < kc < c*c/6:
        raise ValueError("kc must lie strictly between zero and c**2/6")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")
    if isinstance(maxiter, (bool, np.bool_)) or int(maxiter) != maxiter or maxiter < 1:
        raise ValueError("maxiter must be a positive integer")
    if not np.any(values):
        return 0.0
    scale = float(np.median(np.abs(values)) / 0.6745 if initialsc is None else initialsc)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("initialsc must be finite and positive")
    for _ in range(int(maxiter)):
        new_scale = scale * np.sqrt(float(np.mean(TBrho(values / scale, c))) / kc)
        if not np.isfinite(new_scale) or new_scale <= 0:
            return 0.0
        error = abs(new_scale / scale - 1.0)
        scale = new_scale
        if error <= tol:
            return scale
    import warnings
    warnings.warn("Tukey M-scale iteration reached maxiter", ConvergenceWarning, stacklevel=2)
    return scale
