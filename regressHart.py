"""Fit a linear model with an exponential additive variance function."""
import numpy as np

from ._common import Result, integer


def regressHart(y, X, Z, *, intercept=True, initialbeta=None,
                initialgamma=None, maxiter=1000, tol=1e-8, test=False):
    """Estimate regression and heteroskedasticity parameters by FGLS.

    The variance model is ``Var(e_i) = sigma2 * (1 + exp(Z_i @ gamma))``.
    ``Z`` may be a matrix of variance predictors or integer column indices
    into ``X``. A constant is added to both the mean and variance designs.
    Rows with nonfinite observations are removed.

    Parameters
    ----------
    y : array_like, shape (n,)
        Response.
    X : array_like, shape (n, q)
        Mean-model predictors.
    Z : array_like
        Variance predictors (n rows), or zero-based indices of columns in X.
    intercept : bool, default=True
        Include a constant in the mean model.
    initialbeta, initialgamma : array_like, optional
        Initial regression and variance coefficients.
    maxiter : int, default=1000
        Maximum FGLS update count.
    tol : float, default=1e-8
        Relative squared coefficient-change convergence tolerance.
    test : bool, default=False
        Include Wald, likelihood-ratio, and Lagrange-multiplier statistics.

    Returns
    -------
    Result
        ``Beta`` and ``Gamma`` contain estimate, standard error, and t ratio;
        the result also includes fitted variance scale, convergence details,
        and optional heteroskedasticity statistics.
    """
    response = np.asarray(y, dtype=float).reshape(-1)
    predictors = np.asarray(X, dtype=float)
    if predictors.ndim == 1:
        predictors = predictors[:, None]
    if predictors.ndim != 2 or predictors.shape[0] != response.size:
        raise ValueError("X must have one row per response")
    if not isinstance(intercept, (bool, np.bool_)) or not isinstance(test, (bool, np.bool_)):
        raise ValueError("intercept and test must be boolean")
    n_original = len(response)
    variance_input = np.asarray(Z, dtype=float)
    if variance_input.ndim == 2 and variance_input.shape[0] == n_original:
        variance_is_matrix = True
    elif variance_input.ndim == 1 and variance_input.size == n_original:
        variance_is_matrix = True
        variance_input = variance_input[:, None]
    else:
        variance_is_matrix = False
        variance_indices = variance_input.reshape(-1)
        if (not np.isfinite(variance_indices).all()
                or np.any(variance_indices != np.floor(variance_indices))):
            raise ValueError("Z must be a finite predictor matrix or integer column indices")
        variance_indices = variance_indices.astype(int)
        if np.any(variance_indices < 0) or np.any(variance_indices >= predictors.shape[1]):
            raise ValueError("Z column indices must refer to columns of X using zero-based indexing")

    valid = np.isfinite(response) & np.isfinite(predictors).all(axis=1)
    if variance_is_matrix:
        if variance_input.ndim != 2:
            raise ValueError("Z must be a matrix")
        valid &= np.isfinite(variance_input).all(axis=1)
    response = response[valid]
    predictors = predictors[valid]
    if variance_is_matrix:
        variance_input = variance_input[valid]
    if intercept:
        design = np.column_stack((np.ones(len(response)), predictors))
    else:
        design = predictors.copy()
    variance_design = (variance_input if variance_is_matrix else predictors[:, variance_indices])
    variance_design = np.column_stack((np.ones(len(response)), variance_design))
    n, p = design.shape
    if n <= p or variance_design.shape[1] >= n:
        raise ValueError("insufficient observations for the regression and variance designs")
    maxiter = integer(maxiter, "maxiter")
    tol = float(tol)
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")
    try:
        beta = (np.linalg.lstsq(design, response, rcond=None)[0] if initialbeta is None
                else np.asarray(initialbeta, dtype=float).reshape(-1))
    except np.linalg.LinAlgError as exc:
        raise ValueError("initial least-squares fit failed") from exc
    if beta.shape != (p,) or not np.isfinite(beta).all():
        raise ValueError("initialbeta must be finite and match the mean design")
    residual = response - design @ beta
    sigma2_ols = float(residual @ residual / n)
    if sigma2_ols <= 0:
        raise ValueError("response has zero residual variance")
    if initialgamma is None:
        gamma = np.linalg.lstsq(variance_design,
                                n * residual**2 / (residual @ residual) - 1,
                                rcond=None)[0]
    else:
        gamma = np.asarray(initialgamma, dtype=float).reshape(-1)
    if gamma.shape != (variance_design.shape[1],) or not np.isfinite(gamma).all():
        raise ValueError("initialgamma must match the variance design and be finite")

    converged = False
    for iteration in range(1, maxiter + 1):
        linear = np.clip(variance_design @ gamma, -8.0, 8.0)
        exponential = np.exp(linear)
        omega = 1 + exponential
        root_weights = 1 / np.sqrt(omega)
        weighted_design = design * root_weights[:, None]
        weighted_response = response * root_weights
        next_beta = np.linalg.lstsq(weighted_design, weighted_response, rcond=None)[0]
        raw_residual = response - design @ next_beta
        next_sigma2 = float(np.sum((raw_residual / np.sqrt(omega))**2) / n)
        if not np.isfinite(next_sigma2) or next_sigma2 <= 0:
            raise ValueError("variance scale update is nonpositive or nonfinite")
        qweights = exponential / omega
        weighted_z = variance_design * qweights[:, None]
        gamma_step = np.linalg.lstsq(
            weighted_z, raw_residual**2 / (next_sigma2 * omega) - 1,
            rcond=None,
        )[0]
        next_gamma = gamma + gamma_step
        old = np.r_[beta, gamma]
        new = np.r_[next_beta, next_gamma]
        relative_change = float(np.sum((new - old)**2) / max(np.sum(old**2), np.finfo(float).tiny))
        beta, gamma = next_beta, next_gamma
        if relative_change <= tol:
            converged = True
            break

    linear = np.clip(variance_design @ gamma, -8.0, 8.0)
    exponential = np.exp(linear)
    omega = 1 + exponential
    root_weights = 1 / np.sqrt(omega)
    weighted_design = design * root_weights[:, None]
    residual = response - design @ beta
    sigma2 = float(np.sum((residual * root_weights)**2) / n)
    covariance_beta = sigma2 * np.linalg.pinv(weighted_design.T @ weighted_design)
    beta_se = np.sqrt(np.maximum(np.diag(covariance_beta), 0))
    beta_table = np.column_stack((beta, beta_se, beta / beta_se))

    qweights = exponential / omega
    weighted_z = variance_design * qweights[:, None]
    covariance_gamma = 2 * np.linalg.pinv(weighted_z.T @ weighted_z)
    gamma_se = np.sqrt(np.maximum(np.diag(covariance_gamma), 0))
    gamma_table = np.column_stack((gamma, gamma_se, gamma / gamma_se))
    result = Result(Beta=beta_table, Gamma=gamma_table, sigma2=sigma2,
                    typeH="art", converged=converged, iterations=iteration,
                    residuals=residual, variance= sigma2 * omega,
                    logL=float(-0.5 * (np.log(2 * np.pi * sigma2 * omega).sum()
                                       + np.sum(residual**2 / (sigma2 * omega)))))
    if test:
        slopes = gamma[1:]
        slope_cov = covariance_gamma[1:, 1:]
        result.WA = float(slopes @ np.linalg.pinv(slope_cov) @ slopes)
        ols_beta = np.linalg.lstsq(design, response, rcond=None)[0]
        ols_resid = response - design @ ols_beta
        lm_response = ols_resid**2 / np.mean(ols_resid**2) - 1
        fitted_lm = variance_design @ np.linalg.lstsq(variance_design, lm_response, rcond=None)[0]
        result.LM = float(fitted_lm @ fitted_lm / 2)
        restricted_sigma2 = float(ols_resid @ ols_resid / n)
        restricted_deviance = n * (1 + np.log(restricted_sigma2))
        unrestricted_deviance = float(np.log(sigma2 * omega).sum()
                                      + np.sum(residual**2 / (sigma2 * omega)))
        result.LR = float(restricted_deviance - unrestricted_deviance)
        result.LogL = float(-0.5 * (unrestricted_deviance + n * np.log(2 * np.pi)))
    return result
