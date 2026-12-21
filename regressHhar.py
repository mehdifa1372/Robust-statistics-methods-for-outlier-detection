"""Fit a linear model with an exponential Harvey variance function."""
import numpy as np

from ._common import Result, integer


def regressHhar(y, X, Z, *, intercept=True, initialbeta=None,
                initialgamma=None, maxiter=200, tol=1e-8, test=False):
    """Estimate regression coefficients with Harvey-type heteroskedasticity.

    The error variance is ``Var(e_i) = exp(Z_i @ gamma)``. ``Z`` can be a
    variance-predictor matrix with one row per observation or zero-based
    indices selecting columns from ``X``. Constant terms are added to both
    designs.

    Parameters
    ----------
    y : array_like, shape (n,)
        Response values.
    X : array_like, shape (n, q)
        Mean-model predictors.
    Z : array_like
        Variance predictors or zero-based column indices into ``X``.
    intercept : bool, default=True
        Include a constant in the mean model.
    initialbeta, initialgamma : array_like, optional
        Starting coefficient vectors.
    maxiter : int, default=200
        Maximum number of feasible GLS updates.
    tol : float, default=1e-8
        Relative squared coefficient-change convergence tolerance.
    test : bool, default=False
        Include Wald, likelihood-ratio, and Lagrange-multiplier statistics.

    Returns
    -------
    Result
        ``Beta`` and ``Gamma`` contain estimates, standard errors, and t
        ratios. The result also includes fitted variances and convergence
        information.
    """
    response = np.asarray(y, dtype=float).reshape(-1)
    predictors = np.asarray(X, dtype=float)
    if predictors.ndim == 1:
        predictors = predictors[:, None]
    if predictors.ndim != 2 or predictors.shape[0] != response.size:
        raise ValueError("X must have one row per response")
    if not isinstance(intercept, (bool, np.bool_)) or not isinstance(test, (bool, np.bool_)):
        raise ValueError("intercept and test must be boolean")
    n_original = response.size
    variance_input = np.asarray(Z, dtype=float)
    if variance_input.ndim == 2 and variance_input.shape[0] == n_original:
        variance_is_matrix = True
    elif variance_input.ndim == 1 and variance_input.size == n_original:
        variance_is_matrix = True
        variance_input = variance_input[:, None]
    else:
        variance_is_matrix = False
        indices = variance_input.reshape(-1)
        if (not np.isfinite(indices).all()
                or np.any(indices != np.floor(indices))):
            raise ValueError("Z must be a finite predictor matrix or integer column indices")
        indices = indices.astype(int)
        if np.any(indices < 0) or np.any(indices >= predictors.shape[1]):
            raise ValueError("Z indices must use zero-based columns of X")

    valid = np.isfinite(response) & np.isfinite(predictors).all(axis=1)
    if variance_is_matrix:
        valid &= np.isfinite(variance_input).all(axis=1)
    response = response[valid]
    predictors = predictors[valid]
    if variance_is_matrix:
        variance_input = variance_input[valid]
    design = (np.column_stack((np.ones(response.size), predictors))
              if intercept else predictors.copy())
    variance_predictors = variance_input if variance_is_matrix else predictors[:, indices]
    variance_design = np.column_stack((np.ones(response.size), variance_predictors))
    n, p = design.shape
    if n <= p or variance_design.shape[1] >= n:
        raise ValueError("insufficient observations for the regression and variance designs")
    maxiter = integer(maxiter, "maxiter")
    tol = float(tol)
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")

    beta = (np.linalg.lstsq(design, response, rcond=None)[0]
            if initialbeta is None else np.asarray(initialbeta, dtype=float).reshape(-1))
    if beta.shape != (p,) or not np.isfinite(beta).all():
        raise ValueError("initialbeta must be finite and match the mean design")
    residual = response - design @ beta
    if float(residual @ residual) <= 0:
        raise ValueError("response has zero residual variance")
    if initialgamma is None:
        # Harvey's starting regression uses log squared OLS residuals.
        gamma = np.linalg.lstsq(
            variance_design, np.log(np.maximum(residual**2, np.finfo(float).tiny)),
            rcond=None,
        )[0]
    else:
        gamma = np.asarray(initialgamma, dtype=float).reshape(-1)
    if gamma.shape != (variance_design.shape[1],) or not np.isfinite(gamma).all():
        raise ValueError("initialgamma must match the variance design and be finite")

    converged = False
    for iteration in range(1, maxiter + 1):
        variance = np.exp(np.clip(variance_design @ gamma, -20.0, 20.0))
        root_weights = 1.0 / np.sqrt(variance)
        weighted_design = design * root_weights[:, None]
        beta_next = np.linalg.lstsq(weighted_design, response * root_weights, rcond=None)[0]
        residual_next = response - design @ beta_next
        gamma_increment = np.linalg.lstsq(
            variance_design, residual_next**2 / variance - 1, rcond=None,
        )[0]
        gamma_next = gamma + gamma_increment
        old = np.r_[beta, gamma]
        new = np.r_[beta_next, gamma_next]
        change = float(np.sum((new - old)**2) /
                       max(np.sum(old**2), np.finfo(float).tiny))
        beta, gamma = beta_next, gamma_next
        if change <= tol:
            converged = True
            break

    variance = np.exp(np.clip(variance_design @ gamma, -20.0, 20.0))
    root_weights = 1.0 / np.sqrt(variance)
    weighted_design = design * root_weights[:, None]
    residual = response - design @ beta
    covariance_beta = np.linalg.pinv(weighted_design.T @ weighted_design)
    beta_se = np.sqrt(np.maximum(np.diag(covariance_beta), 0))
    beta_table = np.column_stack((beta, beta_se, beta / beta_se))
    weighted_z = variance_design
    covariance_gamma = 2 * np.linalg.pinv(weighted_z.T @ weighted_z)
    gamma_se = np.sqrt(np.maximum(np.diag(covariance_gamma), 0))
    gamma_table = np.column_stack((gamma, gamma_se, gamma / gamma_se))
    log_likelihood = -0.5 * float(
        np.log(2 * np.pi * variance).sum() + np.sum(residual**2 / variance)
    )
    result = Result(
        Beta=beta_table, Gamma=gamma_table, typeH="har", converged=converged,
        iterations=iteration, residuals=residual, variance=variance,
        sigma2=float(np.exp(gamma[0])), alpha=float(gamma[-1]),
        logL=log_likelihood,
    )
    if test:
        slopes = gamma[1:]
        result.WA = float(slopes @ np.linalg.pinv(covariance_gamma[1:, 1:]) @ slopes)
        ols_beta = np.linalg.lstsq(design, response, rcond=None)[0]
        ols_residual = response - design @ ols_beta
        rss = float(ols_residual @ ols_residual)
        restricted = n * (1 + np.log(rss / n))
        unrestricted = float(np.log(variance).sum() + np.sum(residual**2 / variance))
        result.LR = restricted - unrestricted
        lm_response = np.log(np.maximum(ols_residual**2, np.finfo(float).tiny))
        projected = variance_design @ np.linalg.lstsq(variance_design, lm_response, rcond=None)[0]
        result.LM = float(np.sum(projected**2) / 2)
        result.LogL = log_likelihood
    return result
