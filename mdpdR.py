"""Fit linear or nonlinear regression by minimum density power divergence."""

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.stats import norm

from ._common import Result, integer


def mdpdR(y, X, alpha, *, modelfun=None, theta0=None, intercept=True,
          conflev=0.975, MaxIter=1000, TolX=1e-7, yxsave=False):
    """Estimate regression coefficients and scale with Gaussian errors.

    ``modelfun`` may be a callable ``modelfun(beta, X)`` for nonlinear
    regression. Rows with nonfinite response or predictors are omitted.
    Result plots and formatted tables are not produced.
    """
    response = np.asarray(y, dtype=float)
    if response.ndim == 2 and 1 in response.shape:
        response = response.reshape(-1)
    if response.ndim != 1 or response.size == 0:
        raise ValueError("y must be a nonempty vector")
    design = np.asarray(X, dtype=float)
    if design.ndim == 1:
        design = design[:, None]
    if design.ndim != 2 or design.shape[0] != response.size:
        raise ValueError("X must be a matrix with one row per observation in y")
    if not isinstance(intercept, (bool, np.bool_)):
        raise ValueError("intercept must be True or False")
    alpha = float(alpha)
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be finite and between 0 and 1")
    conflev = float(conflev)
    if not np.isfinite(conflev) or not 0 < conflev < 1:
        raise ValueError("conflev must be between 0 and 1")
    MaxIter = integer(MaxIter, "MaxIter")
    TolX = float(TolX)
    if not np.isfinite(TolX) or TolX <= 0:
        raise ValueError("TolX must be finite and positive")
    if modelfun is not None and not callable(modelfun):
        raise ValueError("modelfun must be callable or None")
    if not isinstance(yxsave, (bool, np.bool_)):
        raise ValueError("yxsave must be True or False")

    valid = np.isfinite(response) & np.isfinite(design).all(axis=1)
    response, design = response[valid], design[valid]
    if intercept and modelfun is None:
        design = np.column_stack((np.ones(response.size), design))
    n = response.size
    p = design.shape[1]
    if n <= p:
        raise ValueError("Need more complete observations than regression coefficients")
    if modelfun is None and np.linalg.matrix_rank(design) < p:
        raise ValueError("Regression design must have full column rank")

    if modelfun is None:
        beta_start = np.linalg.lstsq(design, response, rcond=None)[0]
        fitted_start = design @ beta_start
    else:
        if theta0 is None:
            beta_guess = np.zeros(p)
            initial_fit = least_squares(
                lambda beta: np.asarray(modelfun(beta, design), dtype=float).reshape(-1) - response,
                beta_guess, max_nfev=MaxIter, xtol=TolX, ftol=TolX, gtol=TolX,
            )
            beta_start = initial_fit.x
        else:
            theta_initial = np.asarray(theta0, dtype=float).reshape(-1)
            if theta_initial.size < 2 or not np.isfinite(theta_initial).all():
                raise ValueError("theta0 must contain initial coefficients and a positive scale")
            beta_start = theta_initial[:-1]
        fitted_start = np.asarray(modelfun(beta_start, design), dtype=float).reshape(-1)
        if fitted_start.size != n or not np.isfinite(fitted_start).all():
            raise ValueError("modelfun must return one finite fitted value per observation")

    if theta0 is not None and not (alpha == 0 and modelfun is None):
        theta_initial = np.asarray(theta0, dtype=float).reshape(-1)
        if theta_initial.size != p + 1 or not np.isfinite(theta_initial).all() or theta_initial[-1] <= 0:
            raise ValueError("theta0 must have length p+1 and end with a positive scale")
        beta_start = theta_initial[:-1]
        initial_scale = float(theta_initial[-1])
    else:
        initial_residual = response - fitted_start
        initial_scale = float(np.sqrt(np.sum(initial_residual**2) / max(n - p, 1)))
    if initial_scale <= np.finfo(float).tiny:
        initial_scale = max(float(np.std(response)), 1.0) * 1e-6

    if alpha == 0:
        if modelfun is None:
            beta = beta_start
            fitted = fitted_start
        else:
            mle_fit = least_squares(
                lambda beta: np.asarray(modelfun(beta, design), dtype=float).reshape(-1) - response,
                beta_start, max_nfev=MaxIter, xtol=TolX, ftol=TolX, gtol=TolX,
            )
            beta = mle_fit.x
            fitted = np.asarray(modelfun(beta, design), dtype=float).reshape(-1)
        residual = response - fitted
        scale = float(np.sqrt(np.sum(residual**2) / (n - p)))
        if scale <= np.finfo(float).tiny:
            raise ValueError("MLE residual scale is zero")
        success = True if modelfun is None else bool(mle_fit.success)
        iterations = 0 if modelfun is None else int(mle_fit.nfev)
        objective_value = 0.0
    else:
        def objective(parameters):
            beta = parameters[:-1]
            log_scale = parameters[-1]
            if not np.isfinite(log_scale) or abs(log_scale) > 300:
                return np.finfo(float).max
            scale = np.exp(log_scale)
            if not np.isfinite(scale) or scale <= 0:
                return np.finfo(float).max
            fitted = design @ beta if modelfun is None else np.asarray(modelfun(beta, design), dtype=float).reshape(-1)
            if fitted.size != n or not np.isfinite(fitted).all():
                return np.finfo(float).max
            residual = response - fitted
            log_density = norm.logpdf(residual / scale) - log_scale
            integral_term = np.exp(-alpha * log_scale - 0.5 * alpha * np.log(2 * np.pi * (1 + alpha)))
            empirical_term = ((1 + alpha) / (alpha * n)) * np.sum(np.exp(alpha * log_density))
            return float(integral_term - empirical_term)

        initial = np.r_[beta_start, np.log(initial_scale)]
        fit = minimize(objective, initial, method="Nelder-Mead",
                       options={"maxiter": MaxIter, "xatol": TolX, "fatol": TolX})
        beta = fit.x[:-1]
        scale = float(np.exp(fit.x[-1]))
        fitted = design @ beta if modelfun is None else np.asarray(modelfun(beta, design), dtype=float).reshape(-1)
        if fitted.size != n or not np.isfinite(fitted).all() or not np.isfinite(scale):
            raise RuntimeError("MDPDE optimization returned invalid fitted values")
        residual = response - fitted
        success = bool(fit.success)
        iterations = int(fit.nit)
        objective_value = float(fit.fun)

    scaled_residuals = residual / scale
    flagged = np.flatnonzero(np.abs(scaled_residuals) > norm.ppf((conflev + 1) / 2))
    outliers = np.flatnonzero(valid)[flagged]
    result = Result(class_name="mdpdR", beta=beta, residuals=scaled_residuals,
                    fittedvalues=fitted, exitflag=1 if success else 0, scale=scale,
                    conflev=conflev, outliers=outliers, alpha=alpha,
                    converged=success, iterations=iterations, valid_rows=valid,
                    objective=objective_value)
    if yxsave:
        result.y = response
        result.X = design[:, 1:] if intercept and modelfun is None else design
    return result
