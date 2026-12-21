"""Estimate a two-regime threshold autoregressive model with regressors."""

import numpy as np

from ._common import Result, integer
from .estregimeTAR import estregimeTAR


def _matrix_or_empty(value, n, name):
    if value is None:
        return np.empty((n, 0), dtype=float)
    array = np.asarray(value, dtype=float)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or array.shape[0] != n:
        raise ValueError(f"{name} must have one row per observation")
    return array


def SETARX(y, p, d, *, trim=0.15, intercept=True, X=None, Z=None):
    """Fit a two-regime SETAR model by searching the threshold minimizing RSS.

    At time ``t``, observations are assigned to regime 1 when ``y[t-d]`` is
    no greater than the threshold, and to regime 2 otherwise. Each regime has
    its own coefficients for the autoregressive lags, exogenous variables,
    deterministic variables, and optional intercept.

    Rows with non-finite response, lag, threshold, or regressor values are
    omitted from estimation. Array indices returned by this Python function
    are zero-based.
    """
    response = np.asarray(y, dtype=float)
    if response.ndim == 2 and 1 in response.shape:
        response = response.reshape(-1)
    if response.ndim != 1 or response.size < 3:
        raise ValueError("y must be a vector with at least three observations")
    n = response.size
    p = integer(p, "p", minimum=0)
    d = integer(d, "d", minimum=1)
    trim = float(trim)
    if not np.isfinite(trim) or not 0.05 <= trim <= 0.45:
        raise ValueError("trim must be between 0.05 and 0.45")
    if not isinstance(intercept, (bool, np.bool_)):
        raise ValueError("intercept must be True or False")

    exogenous = _matrix_or_empty(X, n, "X")
    deterministic = _matrix_or_empty(Z, n, "Z")
    terms = []
    term_names = []
    for lag in range(1, p + 1):
        column = np.full(n, np.nan)
        column[lag:] = response[:-lag]
        terms.append(column)
        term_names.append(f"AR{lag}")
    if exogenous.shape[1]:
        terms.extend(exogenous[:, j] for j in range(exogenous.shape[1]))
        term_names.extend(f"X{j + 1}" for j in range(exogenous.shape[1]))
    if deterministic.shape[1]:
        terms.extend(deterministic[:, j] for j in range(deterministic.shape[1]))
        term_names.extend(f"Z{j + 1}" for j in range(deterministic.shape[1]))
    if intercept:
        terms.append(np.ones(n))
        term_names.append("intercept")
    if not terms:
        raise ValueError("at least one AR, X, Z, or intercept regressor is required")
    design_full = np.column_stack(terms)

    start = max(p, d)
    positions = np.arange(start, n)
    threshold_full = response[positions - d]
    y_model = response[positions]
    design_model = design_full[positions]
    valid = (np.isfinite(y_model) & np.isfinite(threshold_full)
             & np.isfinite(design_model).all(axis=1))
    removed_positions = positions[~valid]
    positions = positions[valid]
    y_model = y_model[valid]
    threshold = threshold_full[valid]
    design = design_model[valid]
    n_model, n_terms = design.shape

    minimum = max(int(np.ceil(trim * n_model)), n_terms + 1)
    if n_model < 2 * minimum:
        raise ValueError("not enough complete observations for two trimmed regimes")
    ordered_values = np.unique(threshold)
    candidates = []
    for lower, upper in zip(ordered_values[:-1], ordered_values[1:]):
        candidate = lower + (upper - lower) / 2
        lower_count = int(np.count_nonzero(threshold <= candidate))
        upper_count = n_model - lower_count
        if lower_count >= minimum and upper_count >= minimum:
            candidates.append(float(candidate))
    if not candidates:
        raise ValueError("no admissible threshold remains after trimming")

    best = None
    for candidate in candidates:
        regime1_mask = threshold <= candidate
        regime2_mask = ~regime1_mask
        fit1 = estregimeTAR(y_model[regime1_mask], design[regime1_mask])
        fit2 = estregimeTAR(y_model[regime2_mask], design[regime2_mask])
        joint_rss = float(fit1.RSS + fit2.RSS)
        if best is None or joint_rss < best[0]:
            best = (joint_rss, candidate, regime1_mask, fit1, fit2)

    if best is None or not np.isfinite(best[0]):
        raise ValueError("all admissible regime fits are rank deficient")

    rss, threshold_hat, regime1_mask, regime1, regime2 = best
    regime2_mask = ~regime1_mask
    fitted = np.full(n, np.nan)
    residuals = np.full(n, np.nan)
    fitted[positions[regime1_mask]] = regime1.yhat
    fitted[positions[regime2_mask]] = regime2.yhat
    residuals[positions[regime1_mask]] = regime1.res
    residuals[positions[regime2_mask]] = regime2.res
    df = max(n_model - 2 * n_terms, 1)
    sigma2 = float(rss / df)

    pooled_fit = estregimeTAR(y_model, design)
    input_result = Result(
        y=y_model.copy(), X=design.copy(), yd=threshold.copy(),
        rmv_obs=removed_positions.copy(), y_full=response.copy(),
        X_full=design_full.copy(), yd_full=np.full(n, np.nan),
        positions=positions.copy(), regressor_names=term_names,
    )
    input_result.yd_full[start:] = response[start - d:n - d]
    return Result(
        method="SETARX", regime1=regime1, regime2=regime2,
        thrhat=threshold_hat, thrvar_ord=np.argsort(threshold),
        sigmaj_2=sigma2, RSSj=rss, yjhat=fitted[positions].copy(),
        resj=residuals[positions].copy(),
        yjhat_full=fitted, resj_full=residuals,
        rmv_col_loop=np.full((len(candidates), 2), "", dtype=object),
        reg=pooled_fit, input=input_result, candidate_thresholds=np.asarray(candidates),
    )
