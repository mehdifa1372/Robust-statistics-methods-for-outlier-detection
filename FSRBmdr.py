"""Compute Bayesian regression forward-search residual and coefficient paths."""

import numpy as np

from ._common import Result, integer
from ._input_checks import _design
from .regressB import regressB


def FSRBmdr(y, X, beta0=None, R=None, tau0=1e-6, n0=1, *, bsb=None,
            init=None, intercept=True, bsbsteps=None):
    """Return Bayesian regression minimum-deletion-residual monitoring paths.

    The result contains ``mdr``, ``Un``, ``BB``, ``BBayes`` and ``S2Bayes``.
    Subset indices use zero-based Python indexing; plotting is omitted.
    """
    response, design, n, p = _design(y, X, intercept, False,
                                     remove_duplicate_constants=False)
    if n < p + 3 or np.linalg.matrix_rank(design) < p:
        raise ValueError("Need at least p+3 observations and a full-rank design")
    prior_mean = np.zeros(p) if beta0 is None else np.asarray(beta0, dtype=float).reshape(-1)
    prior_info = np.eye(p) if R is None else np.asarray(R, dtype=float)
    if prior_mean.shape != (p,) or prior_info.shape != (p, p):
        raise ValueError("beta0 and R dimensions must match the design")
    if not np.isfinite(prior_mean).all() or not np.isfinite(prior_info).all():
        raise ValueError("beta0 and R must be finite")
    if not np.allclose(prior_info, prior_info.T) or np.linalg.eigvalsh(prior_info).min() <= 0:
        raise ValueError("R must be symmetric positive definite")
    if bsb is None or (np.isscalar(bsb) and bsb == 0):
        rng = np.random.default_rng()
        subset = np.sort(rng.choice(n, size=p+2, replace=False))
    else:
        raw = np.asarray(bsb, dtype=float).reshape(-1)
        if (raw.size < p+2 or not np.isfinite(raw).all()
                or np.any(raw != np.floor(raw))):
            raise ValueError("bsb must contain at least p+2 integer row indices")
        subset = raw.astype(int)
        if np.any(subset < 0) or np.any(subset >= n) or np.unique(subset).size != subset.size:
            raise ValueError("bsb indices must be unique and within the data")
    m0 = len(subset)
    starting_subset = subset.copy()
    if np.linalg.matrix_rank(design[subset]) < p:
        raise ValueError("Initial subset design must have full column rank")
    if init is None:
        init = 0 if n < 40 else min(3*p + 1, int(np.floor(.5*(n+p+1))), n-1)
    init = min(n-1, max(integer(init, "init", 0), m0))
    steps = np.arange(init, n+1)
    mdr = np.column_stack((np.arange(init, n), np.full(max(0, n-init), np.nan)))
    un = np.full((max(0, n-init), 11), np.nan)
    if n > init:
        un[:, 0] = np.arange(init+1, n+1)
    bb = np.full((n, steps.size), np.nan)
    bbayes = np.full((steps.size, p+1), np.nan)
    bbayes[:, 0] = steps
    s2bayes = np.full((steps.size, 3), np.nan)
    s2bayes[:, 0] = steps
    saved = set(steps.tolist()) if bsbsteps is None else set(
        np.asarray(bsbsteps, dtype=int).reshape(-1).tolist())

    for m in range(m0, n+1):
        model = regressB(response, design, prior_mean, prior_info, tau0, n0,
                         intercept=False, bsb=subset)
        beta = np.asarray(model.beta1)
        residual = response - design @ beta
        if init <= m <= n:
            row = m-init
            if m in saved:
                bb[subset, row] = subset
            bbayes[row, 1:] = beta
            s2bayes[row, 1] = 1 / model.tau1
            ys = response[subset]
            s2bayes[row, 2] = 1 - np.var(residual[subset]) / max(
                np.var(ys), np.finfo(float).tiny)
        if m == n:
            break
        outside = np.setdiff1d(np.arange(n), subset, assume_unique=False)
        if outside.size:
            pred = np.asarray(model.res)[outside, 1]
            finite = np.abs(pred[np.isfinite(pred)])
            mdr[m-init, 1] = np.min(finite) if finite.size else np.nan
        old = subset
        subset = np.sort(np.argsort(residual**2, kind="stable")[:m+1])
        added = np.setdiff1d(subset, old)
        if m >= init:
            un[m-init, 1:1+min(10, added.size)] = added[:10]

    return Result(mdr=mdr, Un=un, BB=bb, BBayes=bbayes, S2Bayes=s2bayes,
                  beta=bbayes[-1, 1:].copy(), bs=starting_subset,
                  _y=response.copy(), _X=design.copy())
