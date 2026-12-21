"""Fit censored regression models with a Yeo-Johnson response transform."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr
from scipy.stats import t as student_t

from ._common import Result, integer
from .regressCens import _numerical_hessian
from ._transforms import forward_yj


def regressCensTra(y, X, *, left=0.0, right=np.inf, intercept=True,
                   bsb=None, initialbeta=None, initialla=1.0, la0=1.0,
                   mle_bounds=(-5.0, 5.0), max_iter=1000, tol=1e-8):
    """Estimate a censored Gaussian regression with a Yeo-Johnson power."""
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
    bounds = np.asarray(mle_bounds, dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
        raise ValueError("mle_bounds must be a finite increasing pair")
    initialla, la0 = float(initialla), float(la0)
    if not np.isfinite(initialla) or not bounds[0] <= initialla <= bounds[1]:
        raise ValueError("initialla must be finite and inside mle_bounds")
    if not np.isfinite(la0):
        raise ValueError("la0 must be finite")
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
    if uncensored.sum() < p or np.linalg.matrix_rank(design[uncensored]) < p:
        raise ValueError("Uncensored observations must identify all regression coefficients")
    if la0 < bounds[0] or la0 > bounds[1]:
        raise ValueError("la0 must lie inside mle_bounds")

    if initialbeta is None:
        beta0 = np.linalg.lstsq(design[uncensored], response[uncensored], rcond=None)[0]
    else:
        beta0 = np.asarray(initialbeta, dtype=float).reshape(-1)
        if beta0.size != p or not np.isfinite(beta0).all():
            raise ValueError(f"initialbeta must contain {p} finite coefficients")
    residual = response[uncensored] - design[uncensored] @ beta0
    sigma0 = max(float(np.sqrt(np.mean(residual**2))), 1e-6)

    def transformed_data(power):
        transformed = forward_yj(response, power, power)
        log_derivative = np.where(
            response >= 0, power - 1.0, 1.0 - power,
        ) * np.log1p(np.abs(response))
        jacobian = float(np.exp(-np.mean(log_derivative[uncensored])))
        transformed *= jacobian
        transformed_left = (jacobian * forward_yj(np.array([lower]), power, power)[0]
                            if np.isfinite(lower) else lower)
        transformed_right = (jacobian * forward_yj(np.array([upper]), power, power)[0]
                             if np.isfinite(upper) else upper)
        return transformed, transformed_left, transformed_right, jacobian

    def negative_loglikelihood(parameters, fixed_power=None):
        if fixed_power is None:
            beta, log_sigma, power = parameters[:p], parameters[p], parameters[p + 1]
        else:
            beta, log_sigma, power = parameters[:p], parameters[p], fixed_power
        if (not np.isfinite(parameters).all() or not -40 < log_sigma < 40
                or not bounds[0] <= power <= bounds[1]):
            return 1e100
        sigma = np.exp(log_sigma)
        transformed, transformed_left, transformed_right, _ = transformed_data(power)
        location = design @ beta
        contributions = np.empty(n, dtype=float)
        contributions[left_censored] = log_ndtr(
            (transformed_left - location[left_censored]) / sigma)
        contributions[right_censored] = log_ndtr(
            (location[right_censored] - transformed_right) / sigma)
        z = (transformed[uncensored] - location[uncensored]) / sigma
        contributions[uncensored] = (-0.5 * z**2 - log_sigma
                                      - 0.5 * np.log(2 * np.pi))
        return -float(np.sum(contributions))

    full_start = np.r_[beta0, np.log(sigma0), initialla]
    full_bounds = [(None, None)] * p + [(-40, 40), tuple(bounds)]
    full_fit = minimize(
        negative_loglikelihood, full_start, args=(None,), method="L-BFGS-B",
        bounds=full_bounds, options={"maxiter": max_iter, "ftol": tol,
                                     "gtol": tol, "maxls": 50},
    )
    if not np.isfinite(full_fit.fun) or not np.isfinite(full_fit.x).all():
        raise RuntimeError("Censored transformed regression optimization failed")
    estimates = full_fit.x[:p]
    sigma = float(np.exp(full_fit.x[p]))
    power = float(full_fit.x[p + 1])
    hessian = _numerical_hessian(negative_loglikelihood, full_fit.x)
    covariance_unconstrained = np.linalg.pinv(hessian, hermitian=True)
    transform = np.eye(p + 2)
    transform[p, p] = sigma
    covariance = transform @ covariance_unconstrained @ transform.T
    errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))

    null_start = np.r_[estimates, np.log(sigma)]
    null_fit = minimize(
        negative_loglikelihood, null_start, args=(la0,), method="L-BFGS-B",
        bounds=[(None, None)] * p + [(-40, 40)],
        options={"maxiter": max_iter, "ftol": tol, "gtol": tol, "maxls": 50},
    )
    if not np.isfinite(null_fit.fun) or not np.isfinite(null_fit.x).all():
        raise RuntimeError("Restricted censored regression optimization failed")
    _, _, _, jacobian0 = transformed_data(la0)
    likelihood = -float(full_fit.fun)
    likelihood0 = -float(null_fit.fun)
    sign_lr = float(np.sign(power - la0) * np.sqrt(max(0.0, 2 * (likelihood - likelihood0))))
    all_estimates = np.r_[estimates, sigma, power]
    statistics = np.divide(all_estimates, errors, out=np.full_like(all_estimates, np.nan),
                           where=errors > 0)
    pvalues = 2 * student_t.sf(np.abs(statistics), max(n - p, 1))
    transformed, _, _, jacobian = transformed_data(power)
    fitted = design @ estimates
    log_likelihood_no_constants = likelihood + 0.5 * uncensored.sum() * np.log(2 * np.pi)
    return Result(method="regressCensTra", Beta=np.column_stack((all_estimates, errors, statistics)),
                  beta=estimates, sigma=sigma, lambda_=power, la=power,
                  beta0=null_fit.x[:p], jacla0=jacobian0,
                  jacobian=jacobian, LogL=log_likelihood_no_constants,
                  loglikelihood=likelihood, loglikelihood0=likelihood0,
                  signLR=sign_lr, la0=la0,
                  Exflag=1 if full_fit.success else -1,
                  converged=bool(full_fit.success and null_fit.success),
                  optimizer_message=str(full_fit.message), iterations=int(full_fit.nit),
                  tstat=statistics, pval=pvalues, fitted=fitted,
                  transformed_response=transformed, residuals=transformed - fitted,
                  left_censored=int(left_censored.sum()),
                  right_censored=int(right_censored.sum()),
                  uncensored=int(uncensored.sum()), nobs=int(n), units=units,
                  X=design, intercept=bool(intercept), left=lower, right=upper,
                  covariance=covariance, mle_bounds=tuple(bounds))
