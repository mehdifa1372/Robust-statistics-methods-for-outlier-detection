"""Estimate multivariate normal parameters by EM with incomplete observations."""
import numpy as np
from ._common import Result, integer
from .mdImputeCondMean import mdImputeCondMean
from .mdImputeStochastic import mdImputeStochastic


def _expected_moments(data, mean, covariance, weights=None):
    n, p = data.shape
    weights = np.ones(n) if weights is None else np.asarray(weights, dtype=float).reshape(-1)
    if weights.shape != (n,) or np.any(weights < 0) or not np.isfinite(weights).all():
        raise ValueError("weights must be finite nonnegative values matching the rows of Y")
    total_weight = float(weights.sum())
    if total_weight <= 0:
        raise ValueError("At least one observation must have positive weight")
    first = np.zeros(p)
    second = np.zeros((p, p))
    for row, weight in zip(data, weights):
        if weight == 0:
            continue
        observed = np.flatnonzero(~np.isnan(row))
        missing = np.flatnonzero(np.isnan(row))
        expected = mean.copy()
        conditional_cov = np.zeros((p, p))
        if observed.size:
            expected[observed] = row[observed]
        if missing.size and observed.size:
            soo = covariance[np.ix_(observed, observed)]
            smo = covariance[np.ix_(missing, observed)]
            try:
                solved_residual = np.linalg.solve(soo, row[observed] - mean[observed])
                solved_cross = np.linalg.solve(soo, covariance[np.ix_(observed, missing)])
            except np.linalg.LinAlgError as exc:
                raise ValueError("Current covariance is singular for an observed-variable pattern") from exc
            expected[missing] = mean[missing] + smo @ solved_residual
            conditional = covariance[np.ix_(missing, missing)] - smo @ solved_cross
            conditional_cov[np.ix_(missing, missing)] = (conditional + conditional.T) / 2
        elif missing.size:
            conditional_cov = covariance.copy()
        first += weight * expected
        second += weight * (np.outer(expected, expected) + conditional_cov)
    return first / total_weight, second / total_weight


def mdEM(Y, *, mus=None, sigs=None, maxiter=100, tol=1e-5,
         tol_sigma=True, condmeanimp=False, stochimp=False, random_state=None):
    """Return maximum-likelihood mean and covariance estimates under a Gaussian model.

    ``Y`` may contain NaNs. Optional outputs ``Yimp`` and ``stochYimp`` hold
    conditional-mean and conditional-random imputations, respectively.
    """
    data = np.asarray(Y, dtype=float)
    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] == 0 or np.isinf(data).any():
        raise ValueError("Y must be a nonempty matrix that may contain NaNs but not infinities")
    n, p = data.shape
    if np.any(np.all(np.isnan(data), axis=0)):
        raise ValueError("Every variable must have at least one observed value")
    maxiter = integer(maxiter, "maxiter")
    tol = float(tol)
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")
    mean = np.nanmean(data, axis=0) if mus is None else np.asarray(mus, dtype=float).reshape(-1)
    if mean.shape != (p,) or not np.isfinite(mean).all():
        raise ValueError("mus must be a finite vector matching the columns of Y")
    if sigs is None:
        filled = np.where(np.isnan(data), mean, data)
        covariance = np.cov(filled, rowvar=False, bias=True)
        covariance = np.atleast_2d(covariance)
    else:
        covariance = np.asarray(sigs, dtype=float)
    if covariance.shape != (p, p) or not np.isfinite(covariance).all():
        raise ValueError("sigs must be a finite square covariance matrix matching Y")
    if not np.allclose(covariance, covariance.T, rtol=1e-10, atol=1e-12):
        raise ValueError("sigs must be symmetric")
    covariance = (covariance + covariance.T) / 2
    for iteration in range(1, maxiter + 1):
        old_mean, old_covariance = mean.copy(), covariance.copy()
        mean, second = _expected_moments(data, mean, covariance)
        covariance = second - np.outer(mean, mean)
        covariance = (covariance + covariance.T) / 2
        delta_mean = float(np.max(np.abs(mean - old_mean)))
        delta_cov = float(np.max(np.abs(covariance - old_covariance)))
        converged = max(delta_mean, delta_cov) <= tol if tol_sigma else delta_mean <= tol
        if converged:
            break
    else:
        iteration = maxiter
    yimp = mdImputeCondMean(data, mean, covariance) if condmeanimp else np.empty((0, 0))
    stoch_yimp = np.empty((0, 0))
    if stochimp:
        stoch_yimp = mdImputeStochastic(data, mean, covariance, random_state=random_state)
    return Result(loc=mean, cov=covariance, iter=iteration, Yimp=yimp, stochYimp=stoch_yimp)
