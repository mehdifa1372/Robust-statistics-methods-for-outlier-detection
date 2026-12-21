"""Estimate multivariate power-transform parameters by Gaussian likelihood."""
import numpy as np
from scipy.optimize import minimize

from ._common import Result
from ._transforms import transform


def FSMtra(Y, *, family="BoxCox", initial=None, bounds=(-2.0, 2.0),
           maxiter=500, tol=1e-7):
    """Estimate one transformation parameter per variable.

    The transformed observations are fitted with a multivariate Gaussian
    model. ``family`` is ``"BoxCox"`` (positive data) or ``"YeoJohnson"``.
    Returns the estimated parameters, transformed data, Gaussian location and
    covariance, and optimizer diagnostics. Transformation parameters are
    bounded by ``bounds`` (default [-2, 2]).
    """
    data = np.asarray(Y, dtype=float)
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2 or min(data.shape) == 0 or not np.isfinite(data).all():
        raise ValueError("Y must be a nonempty finite vector or matrix")
    n, p = data.shape
    family_names = {"BoxCox": "BC", "YeoJohnson": "YJ", "YJ": "YJ"}
    if family not in family_names:
        raise ValueError("family must be 'BoxCox' or 'YeoJohnson'")
    code = family_names[family]
    if code == "BC" and np.any(data <= 0):
        raise ValueError("Box-Cox transformation requires positive observations")
    limits = np.asarray(bounds, dtype=float)
    if limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] >= limits[1]:
        raise ValueError("bounds must be a finite increasing pair")
    maxiter = int(maxiter)
    tol = float(tol)
    if maxiter < 1 or not np.isfinite(tol) or tol <= 0:
        raise ValueError("maxiter and tol must be positive")
    lam0 = np.zeros(p) if initial is None else np.asarray(initial, dtype=float)
    if lam0.ndim == 0:
        lam0 = np.full(p, lam0)
    if lam0.shape != (p,) or not np.isfinite(lam0).all():
        raise ValueError("initial must be a finite scalar or one value per variable")
    lam0 = np.clip(lam0, limits[0], limits[1])

    def objective(lam):
        try:
            z = transform(data, None, lam, code, Jacobian=False)
            centered = z - z.mean(axis=0)
            cov = centered.T @ centered / n
            sign, logdet = np.linalg.slogdet(cov)
            if sign <= 0 or not np.isfinite(logdet):
                return np.finfo(float).max / 100
            if code == "BC":
                log_jac = np.sum((lam[None, :] - 1) * np.log(data))
            else:
                log_jac = np.sum(np.where(data >= 0,
                                          (lam[None, :] - 1) * np.log1p(data),
                                          (1 - lam[None, :]) * np.log1p(-data)))
            value = n * logdet - 2 * log_jac
            return float(value) if np.isfinite(value) else np.finfo(float).max / 100
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return np.finfo(float).max / 100

    fit = minimize(objective, lam0, method="L-BFGS-B",
                   bounds=[tuple(limits)] * p,
                   options={"maxiter": maxiter, "ftol": tol, "gtol": tol})
    lam = np.asarray(fit.x)
    z = transform(data, None, lam, code, Jacobian=False)
    loc = z.mean(axis=0)
    cov = (z - loc).T @ (z - loc) / n
    return Result(la=lam, Ytra=z, mu=loc, Sigma=cov,
                 objective=float(objective(lam)), converged=bool(fit.success),
                 iterations=int(fit.nit), message=str(fit.message), family=family)
