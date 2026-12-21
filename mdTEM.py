"""Estimate multivariate location and scatter by trimmed EM with missing data."""
import numpy as np
from scipy.stats import chi2
from ._common import Result, integer
from .mahalFS import mahalFS
from .mdEM import _expected_moments
from .mdImputeCondMean import mdImputeCondMean
from .mdPartialMD import mdPartialMD
from .mdPartialMD2full import mdPartialMD2full


def mdTEM(Y, *, alpha=.5, mus=None, sigs=None, maxiter=100, tol=1e-5,
          tol_sigma=True, method="pri", consistencyfactor="global",
          condmeanimp=False):
    """Fit a trimmed Gaussian model to multivariate data with missing entries.

    At each iteration, the rows with the smallest rescaled partial distances
    are retained. Supported distance mappings are ``pri``, ``expScale``,
    ``zMap``, ``detMap``, ``chiMap``, ``betaMap``, and ``impMD``. Scatter
    correction can be ``global`` or ``none``.
    """
    data = np.asarray(Y, dtype=float)
    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] == 0 or np.isinf(data).any():
        raise ValueError("Y must be a nonempty matrix that may contain NaNs but not infinities")
    n, p = data.shape
    if np.any(np.all(np.isnan(data), axis=0)):
        raise ValueError("Every variable must have at least one observed value")
    alpha = float(alpha)
    if not np.isfinite(alpha) or not 0 <= alpha <= .5:
        raise ValueError("alpha must be in [0, 0.5]")
    maxiter = integer(maxiter, "maxiter")
    tol = float(tol)
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")
    method = str(method)
    allowed_methods = {"pri", "expScale", "zMap", "detMap", "chiMap", "betaMap", "impMD"}
    if method not in allowed_methods:
        raise ValueError(f"method must be one of {sorted(allowed_methods)}")
    consistencyfactor = str(consistencyfactor)
    if consistencyfactor not in {"global", "none"}:
        raise ValueError("consistencyfactor must be 'global' or 'none'")
    mean = np.nanmean(data, axis=0) if mus is None else np.asarray(mus, dtype=float).reshape(-1)
    if mean.shape != (p,) or not np.isfinite(mean).all():
        raise ValueError("mus must be finite and match the columns of Y")
    if sigs is None:
        filled = np.where(np.isnan(data), mean, data)
        covariance = np.atleast_2d(np.cov(filled, rowvar=False, bias=True))
    else:
        covariance = np.asarray(sigs, dtype=float)
    if covariance.shape != (p, p) or not np.isfinite(covariance).all():
        raise ValueError("sigs must be a finite covariance matrix matching Y")
    if not np.allclose(covariance, covariance.T, rtol=1e-10, atol=1e-12):
        raise ValueError("sigs must be symmetric")
    covariance = (covariance + covariance.T) / 2

    keep_count = max(1, int(np.floor(n * (1 - alpha))))
    if keep_count <= p:
        raise ValueError("The retained subset must contain more rows than variables")
    history = []
    weights = np.zeros(n)
    adjusted = np.full(n, np.nan)
    factor = 1.0
    threshold = np.nan
    for iteration in range(1, maxiter + 1):
        old_mean, old_cov = mean.copy(), covariance.copy()
        if method == "impMD":
            imputed = mdImputeCondMean(data, mean, covariance)
            adjusted = mahalFS(imputed, mean, covariance)
        else:
            partial, observed = mdPartialMD(data, mean, covariance)
            adjusted = mdPartialMD2full(partial, p, observed, method=method,
                                        Y=data if method == "detMap" else None,
                                        Sigma=covariance if method == "detMap" else None)
        finite = np.flatnonzero(np.isfinite(adjusted))
        if finite.size == 0:
            raise ValueError("No rows have finite adjusted distances")
        retained = finite[np.argsort(adjusted[finite], kind="stable")[:min(keep_count, finite.size)]]
        weights.fill(0)
        weights[retained] = 1
        threshold = float(np.max(adjusted[retained]))
        retained_fraction = retained.size / n
        mean, second = _expected_moments(data, mean, covariance, weights)
        covariance = second - np.outer(mean, mean)
        covariance = (covariance + covariance.T) / 2
        if consistencyfactor == "global":
            cutoff = chi2.ppf(retained_fraction, p)
            factor = float(chi2.cdf(cutoff, p + 2) / retained_fraction)
            if not np.isfinite(factor) or factor <= 0:
                raise ValueError("Unable to compute a positive trimming correction")
            covariance /= factor
        else:
            factor = 1.0
        history.append(float(np.sum(adjusted[retained]) / factor))
        delta_mean = float(np.max(np.abs(mean - old_mean)))
        delta_cov = float(np.max(np.abs(covariance - old_cov)))
        converged = max(delta_mean, delta_cov) <= tol if tol_sigma else delta_mean <= tol
        if converged:
            break
    yimp = mdImputeCondMean(data, mean, covariance) if condmeanimp else np.empty((0, 0))
    return Result(loc=mean, cov=covariance, iter=iteration, weights=weights.copy(),
                  Yimp=yimp, stochYimp=np.empty((0, 0)), obj=np.asarray(history),
                  kfactor=factor, cthr=threshold, adjustedD2=adjusted,
                  consistencyfactor=consistencyfactor)
