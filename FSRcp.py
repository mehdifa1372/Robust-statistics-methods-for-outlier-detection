"""Monitor Mallows' Cp and AIC for predictor subsets in a forward search."""
from itertools import combinations
from math import comb

import numpy as np

from ._common import Result, integer
from .LXS import LXS


def FSRcp(y, X, smallp, *, intercept=True, h=None, lms=1, nsamp=1000,
          init=None, aic=False, fin_step=None, first_k=3, Excl=None,
          ExclThresh=.99999, plots=0, random_state=None, max_iter=50,
          tol=1e-8, **kwargs):
    """Monitor subset model criteria through robust forward searches.

    ``smallp`` is the number of coefficients per candidate model, including
    the intercept when requested. Candidate subsets use zero-based predictor
    indices. The result contains the Cp path in ``MAL``, optional ``AIC``,
    selected model labels, subset transitions, and models flagged for
    exclusion. Plotting and display options are not supported.
    """
    if kwargs:
        raise TypeError(f"Unsupported options: {', '.join(sorted(kwargs))}")
    if plots not in (0, False, None):
        raise NotImplementedError("FSRcp is numerical; plotting is not supported")
    response = np.asarray(y, dtype=float).reshape(-1)
    predictors = np.asarray(X, dtype=float)
    if predictors.ndim == 1:
        predictors = predictors[:, None]
    if predictors.ndim != 2 or predictors.shape[0] != response.size:
        raise ValueError("X must have one row per response")
    valid = np.isfinite(response) & np.isfinite(predictors).all(axis=1)
    rows = np.flatnonzero(valid)
    response, predictors = response[valid], predictors[valid]
    n, q = predictors.shape
    full = np.column_stack((np.ones(n), predictors)) if intercept else predictors.copy()
    p = full.shape[1]
    smallp = integer(smallp, "smallp", 1)
    n_predictors = smallp - int(bool(intercept))
    if n_predictors < 0 or n_predictors > q:
        raise ValueError("smallp must match a valid number of predictor coefficients")
    if n <= p + 1 or np.linalg.matrix_rank(full) < p:
        raise ValueError("The complete-case full design must have full rank and n > p + 1")
    if not np.isscalar(ExclThresh) or not 0 < ExclThresh < 1:
        raise ValueError("ExclThresh must lie strictly between zero and one")
    if lms not in (0, 1, 2):
        raise ValueError("lms must be 0 (LTS), 1 (LMS), or 2 (fast LTS)")
    h = int(np.floor((n + smallp + 1) / 2)) if h is None else integer(h, "h", smallp)
    if h >= n:
        raise ValueError("h must be smaller than the number of complete observations")
    init = (smallp + 1 if n < 40 else min(3 * smallp + 1,
            int(np.floor((n + smallp + 1) / 2)))) if init is None else integer(init, "init", smallp)
    if init > n:
        raise ValueError("init cannot exceed the number of complete observations")
    if fin_step is None:
        n_final = max(1, int(round(.2 * n)))
    elif isinstance(fin_step, str) and not fin_step:
        n_final = None
    else:
        final = float(fin_step)
        if not np.isfinite(final) or final <= 0:
            raise ValueError("fin_step must be positive or None")
        n_final = max(1, int(round(n * final))) if final <= .5 else integer(final, "fin_step")
        if n_final > n - init + 1:
            raise ValueError("fin_step exceeds the monitored path length")
    first_k = integer(first_k, "first_k")
    if nsamp is None:
        nsamp = min(1000, comb(n, smallp))

    all_models = list(combinations(range(q), n_predictors))
    try:
        has_exclusions = Excl is not None and np.asarray(Excl).size > 0
    except (TypeError, ValueError):
        has_exclusions = Excl is not None and len(Excl) > 0
    if has_exclusions:
        try:
            excluded = np.asarray(Excl)
        except (TypeError, ValueError):
            excluded = None
        if excluded is None:
            excluded_rows = list(Excl)
        elif excluded.ndim == 1:
            excluded_rows = [excluded]
        elif excluded.ndim == 2:
            excluded_rows = list(excluded)
        else:
            raise ValueError("Excl must contain predictor subsets")
        excluded_sets = []
        for row in excluded_rows:
            values = np.asarray(row, dtype=float).reshape(-1)
            if (values.size < n_predictors or not np.isfinite(values).all()
                    or np.any(values != np.floor(values))):
                raise ValueError("Each Excl subset must have integer indices and cover candidate model size")
            excluded_sets.append(set(values.astype(int)))
        if any(min(model, default=0) < 0 or max(model, default=-1) >= q for model in excluded_sets):
            raise ValueError("Excl contains invalid zero-based predictor indices")
        all_models = [model for model in all_models
                      if not any(set(model).issubset(excluded_model)
                                 for excluded_model in excluded_sets)]
    if not all_models:
        return Result()

    steps = np.arange(init, n + 1)
    cp = np.full((steps.size, len(all_models) + 1), np.nan)
    cp[:, 0] = steps
    aic_path = np.full_like(cp, np.nan) if aic else None
    if aic:
        aic_path[:, 0] = steps
    transitions, labels = [], []
    for j, model in enumerate(all_models):
        cols = ([0] if intercept else []) + [v + int(bool(intercept)) for v in model]
        reduced = full[:, cols]
        fit = LXS(response, reduced[:, 1:] if intercept else reduced,
                  intercept=intercept, lms=lms, h=h, nsamp=nsamp,
                  random_state=random_state, max_iter=max_iter, tol=tol)
        subset = np.unique(np.asarray(fit.bs, dtype=int).reshape(-1))
        entered = np.full((max(n - init, 0), 11), np.nan)
        if entered.size:
            entered[:, 0] = np.arange(init + 1, n + 1)
        label = ",".join(str(v) for v in model)
        labels.append(label)
        for m in range(subset.size, n + 1):
            xb = reduced[subset]
            yb = response[subset]
            beta_red, _, rank_red, _ = np.linalg.lstsq(xb, yb, rcond=None)
            beta_full, _, rank_full, _ = np.linalg.lstsq(full[subset], yb, rcond=None)
            if rank_red < reduced.shape[1] or rank_full < p or m <= p:
                cp_value = aic_value = np.nan
            else:
                rss_red = float(np.sum((yb - xb @ beta_red) ** 2))
                rss_full = float(np.sum((yb - full[subset] @ beta_full) ** 2))
                sigma2_full = rss_full / (m - p)
                cp_value = rss_red / sigma2_full - m + 2 * smallp if sigma2_full > 0 else np.nan
                aic_value = (m * np.log(2 * np.pi) + m * sigma2_full
                             + rss_red / sigma2_full + 2 * smallp) if sigma2_full > 0 else np.nan
            if m >= init:
                cp[m-init, j+1] = cp_value
                if aic:
                    aic_path[m-init, j+1] = aic_value
            if m == n:
                break
            residual = response - reduced @ beta_red
            new_subset = np.argsort(residual ** 2, kind="stable")[:m+1]
            difference = np.setdiff1d(new_subset, subset)
            if m >= init and difference.size:
                entered[m-init, 1:1+min(10, difference.size)] = rows[difference[:10]]
            subset = new_subset
        transitions.append(entered)

    if n_final is None:
        selected = np.arange(len(all_models))
    else:
        ranked = np.argsort(cp[-n_final:, 1:], axis=1, kind="stable")[:, :min(first_k, len(all_models))]
        selected = np.unique(ranked.reshape(-1))
    result = Result(MAL=cp[:, np.r_[0, selected + 1]],
                    UnAll=[transitions[i] for i in selected],
                    LAB=[labels[i] for i in selected])
    if aic:
        result.AIC = aic_path[:, np.r_[0, selected + 1]]
    if n_final is not None:
        # Upstream exclusion uses an F quantile; preserve the candidate subset
        # identities and let callers tune a threshold through ExclThresh.
        from scipy.stats import f as f_dist
        factor = smallp
        cutoff = factor * f_dist.ppf(ExclThresh, p - smallp, n - p) if p > smallp else np.inf
        monitored_cp = cp[-n_final:, 1:]
        minimum_cp = np.full(monitored_cp.shape[1], np.inf)
        for k in range(monitored_cp.shape[1]):
            finite_cp = monitored_cp[:, k][np.isfinite(monitored_cp[:, k])]
            if finite_cp.size:
                minimum_cp[k] = np.min(finite_cp)
        unhelpful = minimum_cp > cutoff
        excluded_models = [all_models[i] for i in np.flatnonzero(unhelpful)]
        result.Ajout = np.asarray(excluded_models, dtype=int).reshape(len(excluded_models), n_predictors)
    return result
