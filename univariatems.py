"""Screen predictors by fitting separate ordinary and robust regressions."""
import numpy as np
from scipy.stats import t as student_t

from .FSR import FSR
from .LXS import LXS
from ._common import integer


def _linear_summary(y, x):
    design = np.column_stack((np.ones(y.size), x))
    beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank < 2 or y.size <= 2:
        return float(beta[-1]), np.nan, np.nan
    residual = y - design @ beta
    ss_res = float(residual @ residual)
    ss_tot = float(np.sum((y-y.mean())**2))
    r2 = 1 - ss_res/ss_tot if ss_tot > 0 else np.nan
    cov = np.linalg.pinv(design.T @ design)
    mse = ss_res / (y.size - 2)
    se = np.sqrt(max(mse * cov[1, 1], 0))
    pvalue = float(2 * student_t.sf(abs(beta[1] / se), y.size - 2)) if se > 0 else np.nan
    return float(beta[1]), float(r2), pvalue


def univariatems(y, X, *, fsr=True, h=None, nsamp=1000, lms=0,
                 thresh=.10, PredictorNames=None, theoreticalSigns=None,
                 random_state=None):
    """Rank and select predictors using univariate robust regression.

    Missing or infinite observations are omitted separately for each
    predictor. ``X`` must be numeric; categorical predictors should be
    expanded to indicator columns before calling. Returns two pandas frames,
    ``(selected, excluded)``, with ordinary and robust fit statistics.
    Predictor indices are zero-based.
    """
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError("univariatems returns pandas DataFrames; install pandas to use it") from exc
    response = np.asarray(y, dtype=float).reshape(-1)
    design = np.asarray(X, dtype=float)
    if design.ndim == 1:
        design = design[:, None]
    if design.ndim != 2 or design.shape[0] != response.size or design.shape[1] == 0:
        raise ValueError("X must be a nonempty matrix with one row per y value")
    if not isinstance(fsr, (bool, np.bool_)):
        raise ValueError("fsr must be boolean")
    n, p = design.shape
    hmin = int(np.floor((n + 2) / 2))
    h = hmin if h is None else integer(h, "h", hmin)
    if h >= n:
        raise ValueError("h must be smaller than n")
    if lms not in (0, 1, 2):
        raise ValueError("lms must be 0 (LTS), 1 (LMS), or 2 (fast LTS)")
    names = [f"X{j+1}" for j in range(p)] if PredictorNames is None else list(PredictorNames)
    if len(names) != p or len(set(names)) != p:
        raise ValueError("PredictorNames must contain one unique name per column")

    rows = []
    for j in range(p):
        valid = np.isfinite(response) & np.isfinite(design[:, j])
        yj, xj = response[valid], design[valid, j]
        record = {"i": j, "b": np.nan, "R2": np.nan, "pval": np.nan,
                  "brob": np.nan, "R2rob": np.nan, "pvalrob": np.nan, "nout": 0}
        if yj.size > 4 and np.ptp(xj) > 0:
            b, r2, pv = _linear_summary(yj, xj)
            record.update(b=b, R2=r2, pval=pv)
            if fsr:
                start = max(3, min(int(round(.6*yj.size)), yj.size-1))
                robust = FSR(yj, xj[:, None], nsamp=nsamp,
                             random_state=random_state, init=start)
                raw_outliers = np.asarray(robust.outliers, dtype=float).reshape(-1)
                outliers = (raw_outliers[np.isfinite(raw_outliers)].astype(int)
                            if raw_outliers.size else np.empty(0, dtype=int))
            else:
                hj_min = int(np.floor((yj.size + 2) / 2))
                hj = min(h, yj.size - 1)
                if hj < hj_min:
                    hj = hj_min
                robust = LXS(yj, xj[:, None], h=hj, nsamp=nsamp, lms=lms,
                             random_state=random_state)
                outliers = np.asarray(robust.outliers, dtype=int).reshape(-1)
            keep = np.ones(yj.size, dtype=bool)
            keep[outliers] = False
            if keep.sum() > 2:
                br, r2r, pvr = _linear_summary(yj[keep], xj[keep])
                record.update(brob=br, R2rob=r2r, pvalrob=pvr, nout=outliers.size)
        rows.append(record)
    frame = pd.DataFrame(rows, index=names,
                         columns=["i", "b", "R2", "pval", "brob", "R2rob", "pvalrob", "nout"])
    frame["i"] = frame["i"].astype(int)
    if theoreticalSigns is not None:
        signs = np.asarray(theoreticalSigns, dtype=float).reshape(-1)
        if signs.size != p or not np.isfinite(signs).all() or np.any(~np.isin(signs, [-1, 0, 1])):
            raise ValueError("theoreticalSigns must contain one value from {-1,0,1} per predictor")
        frame = frame[np.sign(frame.brob.to_numpy()) * signs >= 0]
    metric = "pvalrob"
    ascending = True
    if isinstance(thresh, dict):
        if len(thresh) != 1:
            raise ValueError("thresh must specify exactly one criterion")
        metric = next(iter(thresh))
        aliases = {"pval": ("pval", True), "pvalrob": ("pvalrob", True),
                   "R2": ("R2", False), "R2rob": ("R2rob", False)}
        if metric not in aliases:
            raise ValueError("thresh criterion must be pval, pvalrob, R2, or R2rob")
        metric, ascending = aliases[metric]
        threshold = float(next(iter(thresh.values())))
    else:
        threshold = float(thresh)
    if not np.isfinite(threshold):
        raise ValueError("thresh must be finite")
    selected_mask = frame[metric] <= threshold if ascending else frame[metric] >= threshold
    selected = frame.loc[selected_mask].sort_values(metric, ascending=ascending, na_position="last")
    excluded = frame.loc[~selected_mask].copy()
    return selected, excluded
