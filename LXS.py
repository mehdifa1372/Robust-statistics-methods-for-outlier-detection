"""Least median/trimmed squares regression with optional concentration steps."""
import numpy as np
from scipy.stats import norm, chi2, t
from ._common import (regression_data, controls, integer, probability, h_size,
                      subset_indices, least_squares, normal_consistency,
                      regression_result, warn_convergence)


def _finite_factor(n, alpha, rew=False):
    # p=1 branch used for the residual scale in the upstream LXS routine.
    if alpha >= 1:
        return 1.0
    a, b, c, d = ((1.11098143415027, 1.5182890270453, -0.66046776772861, 0.88939595831888)
                  if rew else (0.262024211897096, 0.604756680630497, -0.351584646688712, 1.01646567502486))
    f50, f875 = 1 - np.exp(a)/n**b, 1 - np.exp(c)/n**d
    f = f50+(f875-f50)*(alpha-0.5)/0.375 if alpha <= .875 else f875+(1-f875)*(alpha-.875)/.125
    return 1/f if 0.02 <= f <= 1 else 1.0


def _cutoff(h, n, conflev):
    if h == n:
        return norm.ppf((1 + conflev)/2)
    alpha = h/n
    q = chi2.ppf(alpha, 1)
    c2, c3 = chi2.cdf(q, 3), 3*chi2.cdf(q, 5)
    avar = (c3 - 2*q*c2 + alpha*q*q - (q*alpha-c2)**2)/c2**2
    return t.ppf((1+conflev)/2, 2*n/avar)


def _csteps(y, X, beta, h, max_iter, tol):
    previous = None
    history = []
    for iteration in range(1, max_iter+1):
        residuals = y - X@beta
        subset = np.argsort(residuals**2, kind="stable")[:h]
        objective = float(np.sum(residuals[subset]**2))
        history.append(objective)
        if previous is not None and np.array_equal(np.sort(subset), previous):
            return beta, objective, subset, True, iteration, history
        candidate = least_squares(X[subset], y[subset])
        newres = y-X@candidate
        newobjective = float(np.sum(np.sort(newres**2)[:h]))
        if newobjective > objective + tol*max(objective, np.finfo(float).tiny):
            return beta, objective, subset, False, iteration, history
        previous = np.sort(subset)
        beta = candidate
    residuals = y-X@beta
    subset = np.argsort(residuals**2, kind="stable")[:h]
    return beta, float(np.sum(residuals[subset]**2)), subset, False, max_iter, history


def LXS(y, X, *, lms=1, h=None, bdp=None, nsamp=1000, intercept=True,
        rew=False, conflev=.975, random_state=None, max_iter=50, tol=1e-8,
        bestr=5):
    """Fit LMS (lms=1), elemental LTS (lms=0), or fast LTS (lms=2).

    Parameters
    ----------
    y : array, shape (n,)
    X : array, shape (n, p) or (n,)
        Predictors without a constant column when intercept=True.
    h, bdp : optional
        Retained observations or trimming proportion; supply at most one.
    nsamp : int or array
        Number of elementary subsets, 0 for all, or explicit zero-based subsets.
    rew : bool
        Apply a single hard-reweighting least-squares fit.
    random_state : int or numpy.random.Generator, optional
        Controls elementary-subset sampling.

    Returns
    -------
    Result with beta (intercept first), scale, standardized residuals,
    raw_residuals, weights, zero-based outliers, h, bs and objective.

    Notes
    -----
    This release supports the normal reference model and basic reweighting.
    FSDA's SmallSampleCor alternatives and predictor-outlier prefilter are not
    implemented. Unknown keywords raise TypeError. See COMPATIBILITY.md.
    """
    y, X = regression_data(y, X, intercept)
    n, p = X.shape
    max_iter, tol = controls(max_iter, tol)
    bestr = integer(bestr, "bestr")
    conflev = probability(conflev, "conflev")
    if lms not in (0, 1, 2):
        raise ValueError("lms must be 0 (LTS), 1 (LMS), or 2 (fast LTS)")
    h = h_size(n, p, h, bdp)
    if lms == 1 and h == n:
        raise ValueError("LMS requires h<n for its normal-model scale calibration")
    candidates, singular = [], 0
    for indices in subset_indices(n, p, nsamp, random_state):
        try:
            beta = least_squares(X[indices], y[indices])
            if lms == 2:
                beta, objective, _, _, _, _ = _csteps(y, X, beta, h, 3, tol)
            else:
                r2 = np.sort((y-X@beta)**2)
                objective = float(r2[h-1] if lms == 1 else r2[:h].sum())
            candidates.append((objective, beta, indices))
            candidates.sort(key=lambda item: item[0])
            del candidates[bestr:]
        except np.linalg.LinAlgError:
            singular += 1
    if not candidates:
        raise ValueError("No nonsingular elementary subset; increase nsamp or inspect data")
    if lms == 2:
        refined = []
        for _, beta, seed in candidates:
            b, obj, sub, converged, iterations, history = _csteps(y, X, beta, h, max_iter, tol)
            refined.append((obj, b, seed, sub, converged, iterations, history))
        objective, beta, seed, subset, converged, iterations, history = min(refined, key=lambda item:item[0])
        warn_convergence(converged, "LXS")
    else:
        objective, beta, seed = candidates[0]
        subset = np.argsort((y-X@beta)**2, kind="stable")[:h]
        converged, iterations, history = True, 0, [objective]
    if lms == 1:
        # At h=n the normal reference quantile is infinite; use an RMS scale.
        scale = (np.sqrt(objective)/norm.ppf(.5+h/(2*n))*(1+5/(n-p))
                 if h < n else np.sqrt(np.mean((y-X@beta)**2)))
    else:
        scale = np.sqrt(objective/h*normal_consistency(h/n)*_finite_factor(n,h/n))
    raw_beta, raw_scale = beta.copy(), float(scale)
    eps = 100*np.finfo(float).eps*max(np.max(np.abs(y)), np.finfo(float).tiny)
    residuals = y-X@beta
    selected = np.abs(residuals) <= max(scale*_cutoff(h,n,conflev), eps)
    fitweights = np.isin(np.arange(n), subset)
    if rew and selected.sum() > p:
        beta = least_squares(X[selected], y[selected])
        count = selected.sum()
        scale = np.sqrt(np.sum((y-X@beta)[selected]**2)/(count-1)
                        * normal_consistency(count/n)*_finite_factor(n,count/n,True))
        fitweights = selected.copy()
    result = regression_result("LMS" if lms == 1 else "LTS", X, y, beta, scale,
                               fitweights, conflev, h=h, bs=seed, subset=subset,
                               objective=objective, raw_beta=raw_beta, raw_scale=raw_scale,
                               rew=bool(rew), singsub=singular, converged=converged,
                               iterations=iterations, objective_history=np.asarray(history))
    # FSDA uses a t reference for the raw fit, normal reference after reweighting.
    if not rew:
        result["outliers"] = np.flatnonzero(~selected)
    return result
