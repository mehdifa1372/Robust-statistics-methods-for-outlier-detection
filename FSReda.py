"""Regression diagnostics monitored along a Forward Search path."""
import numpy as np
from scipy.stats import chi2, kurtosistest, normaltest, skewtest, t
from ._common import Result, least_squares, normal_consistency, regression_data, integer
from ._search_paths import paths_matrix


def FSReda(y, X, bsb=0, *, conflev=(0.95, 0.99), init=None, intercept=True,
           tstat="scal", wREML=False, random_state=None):
    """Return regression residual, leverage, coefficient, and variance paths.

    ``bsb`` is a zero-based starting subset, or 0 to draw a full-rank subset.
    Missing rows are omitted and their original row indices are returned in
    ``units``. The numerical diagnostic paths are supplied without plots or
    automatic signal detection. ``wREML`` is not implemented.
    """
    if wREML:
        raise NotImplementedError("FSReda wREML variance estimation is not implemented")
    y0 = np.asarray(y, dtype=float).reshape(-1)
    X0 = np.asarray(X, dtype=float)
    if X0.ndim == 1:
        X0 = X0[:, None]
    if X0.ndim != 2 or X0.shape[0] != y0.size:
        raise ValueError("X and y must have the same number of rows")
    valid = np.isfinite(y0) & np.all(np.isfinite(X0), axis=1)
    units = np.flatnonzero(valid)
    yv, Xv = y0[valid], X0[valid]
    yv, design = regression_data(yv, Xv, intercept)
    n, p = design.shape
    if tstat not in ("scal", "trad"):
        raise ValueError("tstat must be 'scal' or 'trad'")
    levels = np.asarray(conflev, dtype=float).reshape(-1)
    if levels.size == 0 or np.any(~np.isfinite(levels)) or np.any((levels <= 0) | (levels >= 1)):
        raise ValueError("conflev values must be in (0, 1)")
    if bsb is None or (np.isscalar(bsb) and bsb == 0):
        rng = np.random.default_rng(random_state)
        subset = None
        for _ in range(1000):
            candidate = np.sort(rng.choice(n, size=p, replace=False))
            if np.linalg.matrix_rank(design[candidate]) == p:
                subset = candidate
                break
        if subset is None:
            raise ValueError("Could not draw a full-rank starting subset")
    else:
        raw = np.asarray(bsb)
        if raw.ndim != 1 or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError("bsb must be a vector of zero-based integer indices")
        if len(np.unique(raw)) != len(raw) or len(raw) < p or np.any(raw < 0) or np.any(raw >= n):
            raise ValueError("bsb must contain distinct valid indices and at least p rows")
        subset = np.sort(raw.astype(int))
    default_init = p + 1 if n < 40 else min(3 * p + 1, int(np.floor(0.5 * (n + p + 1))))
    start = default_init if init is None else integer(init, "init")
    start = max(start, len(subset), p + 1)
    if start > n:
        raise ValueError("init must not exceed the number of complete observations")

    output_steps = np.arange(start, n + 1)
    subsets, betas, residual_path, leverage_path = [], [], [], []
    s2_path, t_path = [], []
    mdr_path, msr_path, normality_path, cook_path = [], [], [], []
    beta_intervals, variance_intervals = [], []
    for m in range(len(subset), n + 1):
        beta = least_squares(design[subset], yv[subset])
        raw_resid = yv - design @ beta
        _, R = np.linalg.qr(design[subset], mode="reduced")
        q = np.linalg.solve(R.T, design.T)
        leverage = np.sum(q * q, axis=0)
        leverage = np.clip(leverage, 0.0, 1.0)
        residual_variance = float(raw_resid[subset] @ raw_resid[subset] / (m - p))
        total = float(np.sum((yv[subset] - np.mean(yv[subset])) ** 2))
        r2 = 1 - float(raw_resid[subset] @ raw_resid[subset]) / total if total > 0 else np.nan
        scale_factor = normal_consistency(m / n)
        scaled_variance = residual_variance / scale_factor
        diagnostic_variance = scaled_variance if tstat == "scal" else residual_variance
        scale = np.sqrt(max(diagnostic_variance, 0.0))
        standardized = raw_resid / scale if scale > np.finfo(float).tiny else np.zeros(n)
        if m >= start:
            subsets.append(subset.copy())
            betas.append(beta)
            residual_path.append(standardized)
            leverage_path.append(np.r_[leverage, np.sum(leverage)])
            model_df = p - 1 if intercept else p
            f_stat = ((total - residual_variance * (m - p)) / model_df) / residual_variance if residual_variance > 0 and model_df > 0 else np.nan
            s2_path.append((m, residual_variance, r2, scaled_variance, f_stat))
            sxx_inv = np.linalg.solve(R, np.linalg.solve(R.T, np.eye(p)))
            se = np.sqrt(np.maximum(np.diag(sxx_inv) * diagnostic_variance, 0.0))
            tvals = np.divide(beta, se, out=np.full(p, np.nan), where=se > 0)
            t_path.append(np.r_[m, tvals])
            df = m - p
            intervals = []
            for level in levels:
                crit = t.ppf((1 + level) / 2, df)
                intervals.extend(np.stack((beta - crit * se, beta + crit * se), axis=0))
            beta_intervals.append(np.asarray(intervals))
            var_row = [m]
            for level in levels:
                alpha = 1 - level
                var_row.extend([df * scaled_variance / chi2.ppf(1 - alpha / 2, df),
                                df * scaled_variance / chi2.ppf(alpha / 2, df)])
            variance_intervals.append(var_row)
            outside = np.setdiff1d(np.arange(n), subset, assume_unique=True)
            abs_std = np.abs(standardized)
            if outside.size and m < n:
                deletion = raw_resid[outside] / np.sqrt(np.maximum(1 + leverage[outside], np.finfo(float).tiny))
                j = int(np.argmin(np.abs(deletion)))
                mdr_path.append((m, deletion[j] / max(scale, np.finfo(float).tiny),
                                 np.partition(abs_std, m)[m]))
            elif m < n:
                mdr_path.append((m, np.nan, np.nan))
            msr_path.append((m, np.max(abs_std), np.partition(abs_std, m-1)[m-1]))
            if m >= 8:
                try:
                    sk = float(skewtest(raw_resid[subset]).statistic)
                    ku = float(kurtosistest(raw_resid[subset]).statistic)
                    no = float(normaltest(raw_resid[subset]).statistic)
                except ValueError:
                    sk = ku = no = np.nan
            else:
                sk = ku = no = np.nan
            normality_path.append((m, sk, ku, no))
            cook = standardized**2 * leverage / (p * np.maximum(1 - leverage, np.finfo(float).eps))
            mod_cook = standardized**2 * leverage / (p * np.maximum((1 - leverage)**2, np.finfo(float).eps))
            cook_path.append((m, np.nanmax(cook), np.nanmax(mod_cook)))
        if m < n:
            score = raw_resid**2
            score[subset] = -np.inf
            subset = np.sort(np.r_[subset, int(np.argmax(score))])
    steps = output_steps
    BB, Un = paths_matrix(subsets, steps, n)
    result = Result(RES=np.asarray(residual_path).T, LEV=np.asarray(leverage_path).T,
                    BB=BB, mdr=np.asarray(mdr_path), msr=np.asarray(msr_path),
                    nor=np.asarray(normality_path), Bols=np.column_stack((steps, betas)),
                    S2=np.asarray(s2_path), coo=np.asarray(cook_path), Tols=np.asarray(t_path),
                    Un=Un, betaINT=np.asarray(beta_intervals).reshape(len(steps), 2 * len(levels), p),
                    sigma2INT=np.asarray(variance_intervals), y=yv, X=design,
                    class_name="FSReda", steps=steps, subset_path=subsets, tstat=tstat)
    result["class"] = "FSReda"
    return result
