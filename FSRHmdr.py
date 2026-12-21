"""Compute heteroskedastic forward-search residual and coefficient paths."""
import numpy as np

from ._common import Result, integer
from .LXS import LXS
from .regressH import regressH


def FSRHmdr(y, X, Z, bsb=None, *, init=None, h=None, nsamp=1000,
            lms=1, typeH="art", intercept=True, random_state=None,
            bsbsteps=None, maxiter=200, tol=1e-7):
    """Monitor minimum deletion residuals in a heteroskedastic search.

    ``Z`` is either a variance-predictor matrix or zero-based predictor
    column indices into ``X``. The returned ``Result`` contains ``mdr``,
    ``Un``, ``BB``, ``Bgls``, ``S2``, ``Hetero``, ``WEI`` and the starting
    subset ``bs``. Observation indices are zero-based. Plotting is omitted.
    """
    response = np.asarray(y, dtype=float).reshape(-1)
    predictors = np.asarray(X, dtype=float)
    if predictors.ndim == 1:
        predictors = predictors[:, None]
    if predictors.ndim != 2 or predictors.shape[0] != response.size:
        raise ValueError("X must have one row per response")
    if not isinstance(intercept, (bool, np.bool_)):
        raise ValueError("intercept must be boolean")
    kind = str(typeH).strip().lower()
    if kind not in {"art", "har"}:
        raise ValueError("typeH must be 'art' or 'har'")
    n0, q = predictors.shape
    z_input = np.asarray(Z, dtype=float)
    if z_input.ndim == 2 and z_input.shape[0] == n0:
        variance = z_input
    elif z_input.ndim == 1 and z_input.size == n0:
        variance = z_input[:, None]
    else:
        columns = z_input.reshape(-1)
        if (columns.size == 0 or not np.isfinite(columns).all()
                or np.any(columns != np.floor(columns))):
            raise ValueError("Z must be a variance matrix or integer predictor-column indices")
        columns = columns.astype(int)
        if np.any(columns < 0) or np.any(columns >= q):
            raise ValueError("Z column indices must be zero-based columns of X")
        variance = predictors[:, columns]
    valid = np.isfinite(response) & np.isfinite(predictors).all(axis=1)
    valid &= np.isfinite(variance).all(axis=1)
    row_index = np.flatnonzero(valid)
    response, predictors, variance = response[valid], predictors[valid], variance[valid]
    n, r = response.size, variance.shape[1]
    mean_design = np.column_stack((np.ones(n), predictors)) if intercept else predictors.copy()
    p = mean_design.shape[1]
    if n <= max(p, r + 1) + 1 or np.linalg.matrix_rank(mean_design) < p:
        raise ValueError("Too few complete rows or rank-deficient mean design")
    if bsb is None or (np.isscalar(bsb) and bsb == 0):
        minimum_h = max(p + 1, r + 2)
        fit_h = max(minimum_h, (n + p + 1) // 2) if h is None else integer(h, "h", minimum_h)
        if fit_h >= n:
            raise ValueError("h must be smaller than the complete-case sample size")
        fit = LXS(response, predictors, h=fit_h, lms=lms, nsamp=nsamp,
                  intercept=intercept, random_state=random_state)
        subset = np.unique(np.asarray(fit.bs, dtype=int).reshape(-1))
        starting_subset = subset.copy()
    else:
        raw = np.asarray(bsb, dtype=float).reshape(-1)
        if (raw.size < p or not np.isfinite(raw).all()
                or np.any(raw != np.floor(raw))):
            raise ValueError("bsb must contain at least p integer row indices")
        subset = raw.astype(int)
        if np.any(subset < 0) or np.any(subset >= n) or np.unique(subset).size != subset.size:
            raise ValueError("bsb indices must be unique and in the complete-case range")
        starting_subset = subset.copy()
    m0 = subset.size
    init_default = max(p + 1, r + 2) if n < 40 else max(
        r + 2, min(3*p + 1, (n + p + 1)//2))
    init = init_default if init is None else integer(init, "init", p + 1)
    init = min(n - 1, max(init, m0, r + 2))
    if m0 <= max(p, r + 1):
        raise ValueError("Initial subset is too small for the mean and variance fits")
    steps = np.arange(init, n + 1)
    mdr = np.column_stack((np.arange(init, n), np.full(max(0, n-init), np.nan)))
    un = np.full((max(0, n-init), 11), np.nan)
    if n > init:
        un[:, 0] = np.arange(init + 1, n + 1)
    bgls = np.full((steps.size, p + 1), np.nan)
    bgls[:, 0] = steps
    s2 = np.full((steps.size, 3), np.nan)
    s2[:, 0] = steps
    hetero = np.full((steps.size, r + 2), np.nan)
    hetero[:, 0] = steps
    bb = np.full((n, steps.size), np.nan)
    wei = np.full((n, steps.size), np.nan)
    if bsbsteps is None or (np.isscalar(bsbsteps) and bsbsteps == 0):
        saved_steps = set(steps.astype(int).tolist())
    else:
        requested = np.asarray(bsbsteps, dtype=int).reshape(-1)
        saved_steps = set(int(v) for v in requested if init <= v <= n)

    design_all = mean_design
    for m in range(m0, n + 1):
        model = regressH(response[subset], predictors[subset], variance[subset],
                         typeH=kind, intercept=intercept, maxiter=maxiter, tol=tol)
        beta = np.asarray(model.Beta, dtype=float)[:, 0]
        gamma = np.asarray(model.Gamma, dtype=float)[:, 0]
        sigma2 = float(model.sigma2)
        if kind == "art":
            omega = 1 + np.exp(np.clip(gamma[0] + variance @ gamma[1:], -8, 8))
        else:
            omega = np.exp(np.clip(variance @ gamma[1:], -20, 20))
        rootw = 1 / np.sqrt(omega)
        weighted_design = design_all * rootw[:, None]
        weighted_response = response * rootw
        residual = weighted_response - weighted_design @ beta
        if init <= m <= n:
            ix = m - init
            bgls[ix, 1:] = beta
            hetero[ix, 1:] = gamma
            subset_residual = residual[subset]
            sigma2_path = float(subset_residual @ subset_residual / max(m-p, 1))
            s2[ix, 1] = sigma2_path
            s2[ix, 2] = (1 - np.var(subset_residual) / max(np.var(weighted_response[subset]),
                                                            np.finfo(float).tiny))
            if m in saved_steps:
                bb[subset, ix] = subset
                wei[:, ix] = rootw
        if m == n:
            break
        outside = np.setdiff1d(np.arange(n), subset, assume_unique=False)
        gram = weighted_design[subset].T @ weighted_design[subset]
        if np.linalg.matrix_rank(gram) < p:
            raise ValueError(f"Forward subset is rank deficient at m={m}")
        leverage = np.einsum("ij,jk,ik->i", weighted_design[outside],
                             np.linalg.pinv(gram), weighted_design[outside])
        scaled_square = residual[outside]**2 / np.maximum(1 + leverage, np.finfo(float).tiny)
        mdr[m-init, 1] = np.sqrt(max(float(np.min(scaled_square)), 0) / sigma2)
        old = subset
        subset = np.sort(np.argsort(residual**2, kind="stable")[:m+1])
        added = np.setdiff1d(subset, old)
        un[m-init, 1:1+min(10, added.size)] = row_index[added[:10]]

    return Result(mdr=mdr, Un=un, BB=bb, Bgls=bgls, S2=s2,
                  Hetero=hetero, WEI=wei,
                  bs=row_index[starting_subset], rowIndex=row_index,
                  y=response, X=mean_design, typeH=kind)
