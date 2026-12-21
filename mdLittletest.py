"""Test whether multivariate missingness is completely at random."""
from collections import OrderedDict

import numpy as np
from scipy.stats import chi2

from ._common import Result, integer
from .mdEM import mdEM


def mdLittletest(Y, *, emOut=None, maxiter=200, tol=1e-7):
    """Compute Little's chi-square test for missing completely at random.

    The EM maximum-likelihood mean and covariance are estimated from ``Y``
    unless supplied through ``emOut``. Fully missing rows are ignored.
    ``patternInfo`` contains counts and contributions for each pattern.
    """
    data = np.asarray(Y, dtype=float)
    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] == 0 or np.isinf(data).any():
        raise ValueError("Y must be a nonempty numeric matrix that may contain NaNs but not infinities")
    _, p = data.shape
    maxiter = integer(maxiter, "maxiter")
    tol = float(tol)
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")

    if emOut is None:
        em_result = mdEM(data, maxiter=maxiter, tol=tol)
        mean = np.asarray(em_result.loc, dtype=float).reshape(-1)
        covariance = np.asarray(em_result.cov, dtype=float)
    else:
        try:
            mean = np.asarray(emOut["loc"] if isinstance(emOut, dict) else emOut.loc,
                              dtype=float).reshape(-1)
            covariance = np.asarray(emOut["cov"] if isinstance(emOut, dict) else emOut.cov,
                                    dtype=float)
        except (AttributeError, KeyError, TypeError) as exc:
            raise ValueError("emOut must provide loc and cov estimates") from exc
    if mean.shape != (p,) or covariance.shape != (p, p):
        raise ValueError("EM location and covariance dimensions must match Y")
    if not np.isfinite(mean).all() or not np.isfinite(covariance).all():
        raise ValueError("EM location and covariance must be finite")
    if not np.allclose(covariance, covariance.T, rtol=1e-10, atol=1e-12):
        raise ValueError("EM covariance must be symmetric")
    covariance = (covariance + covariance.T) / 2

    groups = OrderedDict()
    for i, row in enumerate(data):
        pattern = tuple((~np.isnan(row)).tolist())
        groups.setdefault(pattern, []).append(i)

    patterns, counts, observed_counts = [], [], []
    contributions, condition_numbers = [], []
    statistic = 0.0
    sum_observed = 0
    for pattern, indices in groups.items():
        observed = np.flatnonzero(pattern)
        count = len(indices)
        contribution = 0.0
        condition = np.nan
        if observed.size:
            subcov = covariance[np.ix_(observed, observed)]
            subcov = (subcov + subcov.T) / 2
            try:
                chol = np.linalg.cholesky(subcov)
            except np.linalg.LinAlgError as exc:
                label = "".join("1" if value else "0" for value in pattern)
                raise ValueError(f"Covariance submatrix for pattern {label} must be positive definite") from exc
            sample_mean = data[np.ix_(indices, observed)].mean(axis=0)
            delta = sample_mean - mean[observed]
            solved = np.linalg.solve(chol, delta)
            contribution = float(count * (solved @ solved))
            condition = float(np.linalg.cond(subcov))
            statistic += contribution
            sum_observed += observed.size
        patterns.append(pattern)
        counts.append(count)
        observed_counts.append(observed.size)
        contributions.append(contribution)
        condition_numbers.append(condition)

    df = int(sum_observed - p)
    pvalue = float(chi2.sf(statistic, df)) if df > 0 else np.nan
    pattern_info = Result(
        nPattern=np.asarray(counts, dtype=int),
        pObserved=np.asarray(observed_counts, dtype=int),
        Contribution=np.asarray(contributions, dtype=float),
        CondSigma=np.asarray(condition_numbers, dtype=float),
        rowNames=["".join("1" if value else "0" for value in pattern)
                  for pattern in patterns],
    )
    return Result(stat=float(statistic), df=df, pvalue=pvalue, loc=mean.copy(),
                  cov=covariance.copy(), patterns=np.asarray(patterns, dtype=bool),
                  npatterns=len(patterns), patternInfo=pattern_info)


def mdLittleTest(Y, *, emOut=None, maxiter=200, tol=1e-7):
    """Current FSDA capitalization for Little's MCAR test."""
    return mdLittletest(Y, emOut=emOut, maxiter=maxiter, tol=tol)
