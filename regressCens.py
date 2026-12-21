"""Estimate Gaussian regression models with censored responses."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr
from scipy.stats import t as student_t

from ._common import Result, integer


def _numerical_hessian(function, point):
    """Approximate a scalar function's Hessian by central differences."""
    point = np.asarray(point, dtype=float)
    steps = np.finfo(float).eps ** 0.25 * np.maximum(1.0, np.abs(point))
    size = point.size
    hessian = np.empty((size, size), dtype=float)
    for column in range(size):
        delta = np.zeros(size)
        delta[column] = steps[column]
        plus = np.empty(size)
        minus = np.empty(size)
        for row in range(size):
            axis = np.zeros(size)
            axis[row] = steps[row]
            plus[row] = (function(point + delta + axis)
                         - function(point + delta - axis)) / (2 * steps[row])
            minus[row] = (function(point - delta + axis)
                          - function(point - delta - axis)) / (2 * steps[row])
        hessian[:, column] = (plus - minus) / (2 * steps[column])
    return (hessian + hessian.T) / 2


def regressCens(y, X, *, left=0.0, right=np.inf, intercept=True,
                bsb=None, initialbeta=None, max_iter=1000, tol=1e-8):
    """Fit a normal censored regression model by maximum likelihood.

    ``left`` and ``right`` give the censoring limits. Infinite limits disable
    censoring on that side. ``bsb`` selects zero-based rows used for fitting.
    The result includes coefficient estimates, standard errors and t statistics.
    """
    response = np.asarray(y, dtype=float).reshape(-1)
    predictors = np.asarray(X, dtype=float)
    if predictors.ndim == 1:
        predictors = predictors[:, None]
    if (predictors.ndim != 2 or predictors.shape[0] != response.size
            or predictors.shape[1] == 0):
        raise ValueError("X must have one row per response and at least one column")
    if not isinstance(intercept, (bool, np.bool_)):
        raise ValueError("intercept must be boolean")
    lower, upper = float(left), float(right)
    if np.isnan(lower) or np.isnan(upper) or lower >= upper:
        raise ValueError("left and right must satisfy left < right")
    max_iter = integer(max_iter, "max_iter", minimum=1)
    tol = float(tol)
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")

    complete = np.isfinite(response) & np.isfinite(predictors).all(axis=1)
    units = np.flatnonzero(complete)
    response, predictors = response[complete], predictors[complete]
    if bsb is not None:
        subset = np.asarray(bsb)
        if (subset.ndim != 1 or subset.size == 0
                or not np.issubdtype(subset.dtype, np.number)
                or not np.isfinite(subset).all()
                or np.any(subset != np.floor(subset))):
            raise ValueError("bsb must be a nonempty vector of integer row indices")
        subset = subset.astype(int)
        if np.any(subset < 0) or np.any(subset >= response.size):
            raise ValueError("bsb indices must refer to complete-case rows using zero-based indexing")
        if np.unique(subset).size != subset.size:
            raise ValueError("bsb indices must be distinct")
        response, predictors, units = response[subset], predictors[subset], units[subset]

    design = (np.column_stack((np.ones(response.size), predictors))
              if intercept else predictors.copy())
    n, p = design.shape
    left_censored = np.isfinite(lower) & (response <= lower)
    right_censored = np.isfinite(upper) & (response >= upper)
    uncensored = ~(left_censored | right_censored)
    if np.any(left_censored & right_censored):
        raise ValueError("left and right censoring limits overlap")
    if uncensored.sum() < p or np.linalg.matrix_rank(design[uncensored]) < p:
        raise ValueError("Uncensored observations must identify all regression coefficients")

    if initialbeta is None:
        beta0 = np.linalg.lstsq(design[uncensored], response[uncensored], rcond=None)[0]
    else:
        beta0 = np.asarray(initialbeta, dtype=float).reshape(-1)
        if beta0.size != p or not np.isfinite(beta0).all():
            raise ValueError(f"initialbeta must contain {p} finite coefficients")
    residual = response[uncensored] - design[uncensored] @ beta0
    sigma0 = max(float(np.sqrt(np.mean(residual**2))), 1e-6)
    start = np.r_[beta0, np.log(sigma0)]

    def negative_loglikelihood(parameters):
        beta = parameters[:p]
        log_sigma = parameters[p]
        if not np.isfinite(parameters).all() or not -40 < log_sigma < 40:
            return 1e100
        sigma = np.exp(log_sigma)
        location = design @ beta
        contributions = np.empty(n, dtype=float)
        contributions[left_censored] = log_ndtr((lower - location[left_censored]) / sigma)
        contributions[right_censored] = log_ndtr((location[right_censored] - upper) / sigma)
        z = (response[uncensored] - location[uncensored]) / sigma
        contributions[uncensored] = (-0.5 * z**2 - log_sigma
                                      - 0.5 * np.log(2 * np.pi))
        return -float(np.sum(contributions))

    result = minimize(negative_loglikelihood, start, method="BFGS",
                      options={"maxiter": max_iter, "gtol": tol})
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise RuntimeError("Censored regression optimization did not find a finite solution")
    estimates = result.x[:p]
    sigma = float(np.exp(result.x[p]))
    hessian = _numerical_hessian(negative_loglikelihood, result.x)
    covariance_unconstrained = np.linalg.pinv(hessian, hermitian=True)
    transform = np.eye(p + 1)
    transform[-1, -1] = sigma
    covariance = transform @ covariance_unconstrained @ transform.T
    standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    beta_se = standard_errors[:p]
    sigma_se = standard_errors[p]
    all_estimates = np.r_[estimates, sigma]
    all_errors = np.r_[beta_se, sigma_se]
    statistics = np.divide(all_estimates, all_errors,
                           out=np.full_like(all_estimates, np.nan), where=all_errors > 0)
    degrees = max(int(n - p), 1)
    pvalues = 2 * student_t.sf(np.abs(statistics), degrees)
    fitted = design @ estimates
    log_likelihood = -float(result.fun)
    log_likelihood_no_constants = log_likelihood + 0.5 * uncensored.sum() * np.log(2 * np.pi)
    beta_table = np.column_stack((all_estimates, all_errors, statistics))
    return Result(method="regressCens", Beta=beta_table, beta=estimates,
                  sigma=sigma, sigma_se=float(sigma_se), tstat=statistics,
                  pval=pvalues, LogL=log_likelihood_no_constants,
                  loglikelihood=log_likelihood, Exflag=1 if result.success else -1,
                  optimizer_message=str(result.message), iterations=int(result.nit),
                  converged=bool(result.success), fitted=fitted, residuals=response - fitted,
                  left_censored=int(left_censored.sum()),
                  right_censored=int(right_censored.sum()),
                  uncensored=int(uncensored.sum()), nobs=int(n), units=units,
                  X=design, intercept=bool(intercept), left=lower, right=upper,
                  covariance=covariance)
