"""Detect multiple level shifts in a robust time-series regression."""

import numpy as np
from scipy.stats import f as f_distribution

from ._common import Result, integer, probability
from .LTSts import LTSts


def LTStsLSmult(y, *, alphaLS=0.01, alphaLTS=0.05, bdp=0.1, maxLS=5,
                model=None, msg=False, sampleLS=None, startLS=3,
                thresLS=20, plots=0, nsamp=1000, random_state=None,
                max_iter=50, tol=1e-8):
    """Search iteratively for significant level shifts in a time series.

    Candidate level shifts are fitted using :func:`LTSts`. The shift p-value
    is a partial F-test conditional on the robustly retained observations of
    the candidate fit. Detected shifts are added as step covariates before
    the next search iteration. ``plots`` is accepted for call compatibility
    but no figures are produced. Model shift positions follow LTSts and are
    one-based; returned array indices such as ``outliers`` are zero-based.
    """
    del msg, plots
    response = np.asarray(y, dtype=float)
    if response.ndim == 2 and 1 in response.shape:
        response = response.reshape(-1)
    if response.ndim != 1 or response.size < 3 or not np.isfinite(response).all():
        raise ValueError("y must be a finite vector with at least three observations")
    n = response.size
    alphaLS = probability(alphaLS, "alphaLS")
    alphaLTS = probability(alphaLTS, "alphaLTS")
    bdp = float(bdp)
    if not np.isfinite(bdp) or not 0 < bdp <= 0.5:
        raise ValueError("bdp must be in (0, 0.5]")
    maxLS = integer(maxLS, "maxLS", minimum=0)
    startLS = integer(startLS, "startLS")
    thresLS = integer(thresLS, "thresLS", minimum=0)
    model = {} if model is None else dict(model)
    if "X" not in model or model["X"] is None or np.size(model["X"]) == 0:
        base_covariates = np.empty((n, 0))
    else:
        base_covariates = np.asarray(model["X"], dtype=float)
        if base_covariates.ndim == 1:
            base_covariates = base_covariates[:, None]
        if base_covariates.ndim != 2 or base_covariates.shape[0] != n or not np.isfinite(base_covariates).all():
            raise ValueError("model.X must be a finite matrix with one row per observation")
    model["X"] = base_covariates.copy()
    if sampleLS is None or np.asarray(sampleLS).size == 0:
        candidates = np.arange(startLS, n - startLS + 1, dtype=int)
    else:
        raw_candidates = np.asarray(sampleLS, dtype=float).reshape(-1)
        if not np.isfinite(raw_candidates).all() or np.any(raw_candidates != np.floor(raw_candidates)):
            raise ValueError("sampleLS must contain integer one-based positions")
        candidates = np.unique(raw_candidates.astype(int))
        candidates = candidates[(candidates >= startLS) & (candidates <= n - startLS)]
    if n <= thresLS:
        candidates = np.empty(0, dtype=int)

    shifts, pvalues, directions = [], [], []
    current_model = dict(model)
    current_model["lshift"] = 0
    if isinstance(random_state, np.random.Generator):
        random_state = int(random_state.integers(0, np.iinfo(np.uint32).max))
    seed_sequence = np.random.SeedSequence(random_state)
    seed_stream = iter(seed_sequence.spawn(maxLS + 1))

    def fit_model(fit_model_spec, seed):
        return LTSts(response, model=fit_model_spec, bdp=bdp,
                     conflev=1.0 - alphaLTS, nsamp=nsamp,
                     random_state=int(seed.generate_state(1)[0]),
                     max_iter=max_iter, tol=tol)

    for _ in range(maxLS):
        if candidates.size == 0:
            break
        search_model = dict(current_model)
        search_model["lshift"] = candidates
        candidate_fit = fit_model(search_model, next(seed_stream))
        position = int(candidate_fit.lshift)
        if position not in candidates:
            break

        full_design = np.asarray(candidate_fit.X, dtype=float)
        retained = np.asarray(candidate_fit.weights) > 0
        if retained.sum() <= full_design.shape[1] or full_design.shape[1] < 2:
            candidate_p = 1.0
        else:
            # LTSts appends its tested step column after the base model terms.
            reduced_design = full_design[:, :-1]
            xf, yf = full_design[retained], response[retained]
            xr = reduced_design[retained]
            if (np.linalg.matrix_rank(xf) < xf.shape[1]
                    or np.linalg.matrix_rank(xr) < xr.shape[1]):
                candidate_p = 1.0
            else:
                beta_full = np.linalg.lstsq(xf, yf, rcond=None)[0]
                beta_reduced = np.linalg.lstsq(xr, yf, rcond=None)[0]
                sse_full = float(np.sum((yf - xf @ beta_full) ** 2))
                sse_reduced = float(np.sum((yf - xr @ beta_reduced) ** 2))
                df_resid = yf.size - xf.shape[1]
                if df_resid <= 0 or sse_full <= np.finfo(float).tiny:
                    candidate_p = 1.0
                else:
                    statistic = max(0.0, sse_reduced - sse_full) / (sse_full / df_resid)
                    candidate_p = float(f_distribution.sf(statistic, 1, df_resid))
        if candidate_p >= alphaLS:
            break

        shifts.append(position)
        pvalues.append(candidate_p)
        idx = position - 1
        before = candidate_fit.yhat[idx - 1] if idx > 0 else np.nan
        directions.append(float(np.sign(candidate_fit.yhat[idx] - before)) if np.isfinite(before) else np.nan)
        step = (np.arange(n) + 1 >= position).astype(float)
        current_model["X"] = np.column_stack((np.asarray(current_model["X"]), step))
        candidates = candidates[candidates != position]

    current_model["lshift"] = 0
    final_fit = fit_model(current_model, next(seed_stream))
    good = np.asarray(final_fit.weights) > 0
    if np.any(good):
        residual = response[good] - final_fit.yhat[good]
        total = response[good] - np.mean(response[good])
        denominator = float(total @ total)
        r2 = 1.0 - float(residual @ residual) / denominator if denominator > 0 else np.nan
    else:
        r2 = np.nan
    return Result(method="LTStsLSmult", R2=float(r2), yhat=final_fit.yhat,
                  LSpos=np.asarray(shifts, dtype=int), LSpval=np.asarray(pvalues),
                  LSud=np.asarray(directions), outliers=final_fit.outliers,
                  outX=final_fit.X, Btable=final_fit.B,
                  outLTSts=final_fit, model=current_model,
                  alphaLS=alphaLS, alphaLTS=alphaLTS,
                  class_name="LTStsLSmult", **{"class": "LTStsLSmult"})
