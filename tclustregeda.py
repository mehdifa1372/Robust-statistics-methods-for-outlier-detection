"""Track regression cluster fits across trimming levels."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from ._common import Result
from .tclustreg import tclustreg


def _align_labels(fit, reference):
    """Relabel component outputs to match a preceding fit."""
    coefficients = np.asarray(fit.bopt)
    previous = np.asarray(reference.bopt)
    k = coefficients.shape[1]
    scales = np.maximum(np.std(np.column_stack((coefficients, previous)), axis=1), 1e-8)
    cost = np.sum(((previous[:, :, None] - coefficients[:, None, :])
                   / scales[:, None, None]) ** 2, axis=0)
    if hasattr(fit, "sigma2opt") and hasattr(reference, "sigma2opt"):
        current_var = np.log(np.maximum(fit.sigma2opt, np.finfo(float).tiny))
        prior_var = np.log(np.maximum(reference.sigma2opt, np.finfo(float).tiny))
        cost += (prior_var[:, None] - current_var[None, :]) ** 2
    rows, cols = linear_sum_assignment(cost)
    order = cols[np.argsort(rows)]
    inverse = np.empty(k, dtype=int)
    inverse[order] = np.arange(k)
    fit.bopt = fit.bopt[:, order].copy()
    fit.sigma2opt = fit.sigma2opt[order].copy()
    fit.sigma2opt_corr = fit.sigma2opt_corr[order].copy()
    fit.idx = np.where(fit.idx >= 0, inverse[np.maximum(fit.idx, 0)], fit.idx)
    fit.postprobopt = fit.postprobopt[:, order].copy()
    fit.bs = fit.bs.reshape(k, -1)[order].copy()
    if hasattr(fit, "muXopt"):
        fit.muXopt = fit.muXopt[order].copy()
        fit.sigmaXopt = fit.sigmaXopt[:, :, order].copy()
    if hasattr(fit, "siz") and fit.siz.shape[0] >= k + 2:
        fit.siz[2:2 + k] = fit.siz[2:2 + k][order]
        fit.siz[2:2 + k, 0] = np.arange(k)
    return fit


def tclustregeda(y, X, k, alphaLik=(0.1, 0.05, 0.0), restrfact=12.0, *,
                 alphaX=0.0, intercept=True, mixt=0, equalweights=False,
                 nsamp=100, refsteps=10, reftol=1e-7, commonslope=False,
                 random_state=None):
    """Fit trimmed regression clusters over a sequence of trimming levels."""
    levels = np.asarray(alphaLik, dtype=float).reshape(-1)
    if (levels.size == 0 or not np.isfinite(levels).all()
            or np.any((levels < 0) | (levels > 0.5))):
        raise ValueError("alphaLik must contain values in [0, 0.5]")
    levels = np.unique(levels)[::-1]
    rng = (random_state if isinstance(random_state, np.random.Generator)
           else np.random.default_rng(random_state))
    aligned = []
    for level in levels:
        fit = tclustreg(
            y, X, k, restrfact, float(level), alphaX,
            intercept=intercept, mixt=mixt, equalweights=equalweights,
            nsamp=nsamp, refsteps=refsteps, reftol=reftol,
            commonslope=commonslope, random_state=rng,
        )
        if aligned:
            fit = _align_labels(fit, aligned[-1])
        aligned.append(fit)
    fits = tuple(aligned)
    return Result(
        method="tclustregeda", alphaLik=levels, fits=fits,
        objective=np.asarray([fit.obj for fit in fits]),
        idx=tuple(fit.idx.copy() for fit in fits),
        coefficients=tuple(fit.bopt.copy() for fit in fits),
        variances=tuple(fit.sigma2opt.copy() for fit in fits),
        outliers=tuple(fit.outliers.copy() for fit in fits),
        sizes=tuple(fit.siz.copy() for fit in fits),
    )
