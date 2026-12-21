"""Generate missing values according to a logistic MAR mechanism."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit


def mdMARsimulate(Y, *, obsCols=None, missCols=None, missRate=.3, beta=1.5,
                  alphaInterval=(-10, 10), random_state=None, msg=False):
    """Add missing values using a logistic model driven by observed columns.

    Column indices use Python's zero-based convention. The intercept for each
    target column is calibrated so its average Bernoulli missingness
    probability equals the requested ``missRate``. Returns the modified data
    and a diagnostics dictionary. Plotting options are omitted.
    """
    data = np.asarray(Y, dtype=float)
    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] < 2:
        raise ValueError("Y must be a matrix with at least two columns")
    n, p = data.shape
    def indices(value, default):
        raw = np.asarray(default if value is None else value, dtype=float).reshape(-1)
        if not np.isfinite(raw).all() or np.any(raw != np.floor(raw)):
            raise ValueError("Column indices must be finite integers")
        return raw.astype(int)

    observed_cols = indices(obsCols, [0])
    missing_cols = indices(missCols, list(range(1, p)))
    if observed_cols.size == 0 or missing_cols.size == 0:
        raise ValueError("obsCols and missCols must be nonempty")
    if (np.any(observed_cols < 0) or np.any(observed_cols >= p) or
            np.any(missing_cols < 0) or np.any(missing_cols >= p)):
        raise ValueError("Column indices are out of range")
    if np.unique(observed_cols).size != observed_cols.size or np.unique(missing_cols).size != missing_cols.size:
        raise ValueError("Column indices must not contain duplicates")
    if np.intersect1d(observed_cols, missing_cols).size:
        raise ValueError("obsCols and missCols must be disjoint")
    drivers = data[:, observed_cols]
    if not np.isfinite(drivers).all():
        raise ValueError("Columns in obsCols must contain only finite values")
    rates = np.asarray(missRate, dtype=float).reshape(-1)
    if rates.size == 1:
        rates = np.repeat(rates, missing_cols.size)
    if rates.size != missing_cols.size or not np.isfinite(rates).all() or np.any((rates < 0) | (rates > 1)):
        raise ValueError("missRate must be in [0, 1] and scalar or match missCols")
    coefficients = np.asarray(beta, dtype=float)
    if not coefficients.size or not np.isfinite(coefficients).all():
        raise ValueError("beta must contain finite coefficients")
    nobs, nmiss = observed_cols.size, missing_cols.size
    if coefficients.ndim == 0:
        slopes = np.full((nobs, nmiss), float(coefficients))
    elif coefficients.ndim == 1 and coefficients.size == nobs:
        slopes = np.repeat(coefficients[:, None], nmiss, axis=1)
    elif coefficients.ndim == 1 and nobs == 1 and coefficients.size == nmiss:
        slopes = coefficients.reshape(1, nmiss)
    elif coefficients.shape == (nobs, nmiss):
        slopes = coefficients
    else:
        raise ValueError("beta must be scalar, a matching vector, or an obsCols-by-missCols matrix")
    interval = np.asarray(alphaInterval, dtype=float).reshape(-1)
    if interval.size != 2 or not np.isfinite(interval).all() or interval[0] >= interval[1]:
        raise ValueError("alphaInterval must contain two increasing finite values")
    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    alphas = np.empty(nmiss)
    probabilities = np.empty((n, nmiss))
    for j, rate in enumerate(rates):
        eta = drivers @ slopes[:, j]
        if rate == 0:
            alphas[j], probabilities[:, j] = -np.inf, 0.0
        elif rate == 1:
            alphas[j], probabilities[:, j] = np.inf, 1.0
        else:
            objective = lambda a: float(np.mean(expit(a + eta)) - rate)
            lo, hi = interval
            for _ in range(50):
                if objective(lo) <= 0 <= objective(hi):
                    break
                width = hi - lo
                midpoint = (lo + hi) / 2
                lo, hi = midpoint - width, midpoint + width
            else:
                raise ValueError(f"Unable to bracket alpha for missing column {missing_cols[j]}")
            alphas[j] = brentq(objective, lo, hi)
            probabilities[:, j] = expit(alphas[j] + eta)

    generated = rng.random((n, nmiss)) < probabilities
    result = data.copy()
    before = np.isnan(result[:, missing_cols])
    target = result[:, missing_cols]
    target[generated] = np.nan
    result[:, missing_cols] = target
    effective = generated & ~before
    mask = np.isnan(result)
    patterns, counts = np.unique(mask, axis=0, return_counts=True)
    order = np.argsort(-counts, kind="stable")
    pattern_table = [
        {"Pattern_0obs_1mis": "".join("1" if bit else "0" for bit in patterns[i]),
         "Count": int(counts[i]), "Proportion": float(counts[i] / n)}
        for i in order
    ]
    out = {
        "alpha": alphas,
        "beta": slopes,
        "missRateTarget": rates,
        "missRateGeneratedMissCols": float(np.mean(generated)),
        "missRateNewMissCols": float(np.mean(effective)),
        "missRateObtainedMissCols": float(np.mean(mask[:, missing_cols])),
        "missRateObtainedAll": float(np.mean(mask)),
        "patternTable": pattern_table,
        "obsCols": observed_cols,
        "missCols": missing_cols,
        "class": "mdMARsimulate",
    }
    if msg:
        print(f"Target missingness in missCols: {rates}")
        print(f"Generated missingness: {out['missRateGeneratedMissCols']:.4f}")
        print(f"Final missingness in Y: {out['missRateObtainedAll']:.4f}")
    return result, out
