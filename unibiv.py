"""Count robust univariate and pairwise bivariate outlier flags."""

import numpy as np
from scipy.stats import chi2, kendalltau, rankdata


def _robust_scale(x, madcoef):
    center = np.median(x)
    scale = madcoef * np.median(np.abs(x - center))
    if scale == 0:
        q25, q75 = np.percentile(x, [25, 75])
        scale = (q75 - q25) / 1.349
    if scale == 0:
        scale = np.mean(np.abs(x - np.mean(x)))
    return float(center), float(scale)


def _repeated_median_slope(x, y):
    slopes = []
    for i in range(x.size):
        dx = x - x[i]
        use = dx != 0
        if np.any(use):
            slopes.append(np.median((y[use] - y[i]) / dx[use]))
    return float(np.median(slopes)) if slopes else np.nan


def _correlation(x, y, sx, sy, method):
    if method == 1:
        bxy = _repeated_median_slope(x, y)
        byx = _repeated_median_slope(y, x)
        product = bxy * byx
        if not np.isfinite(product) or product <= 0:
            return 0.0
        return float(np.sign(bxy) * np.sqrt(product))
    if method == 2:
        rx, ry = rankdata(x), rankdata(y)
        corr = np.corrcoef(rx, ry)[0, 1]
        return float(2 * np.sin(np.pi * corr / 6))
    if method == 3:
        tau = kendalltau(x, y, variant="b").statistic
        return float(np.sin(np.pi * tau / 2)) if np.isfinite(tau) else 0.0
    if method == 4:
        same_quadrant = np.mean((x >= np.median(x)) == (y >= np.median(y)))
        return float(np.sin(np.pi * (same_quadrant - 0.5)))
    return float(np.corrcoef((x - np.median(x)) / sx,
                             (y - np.median(y)) / sy)[0, 1])


def unibiv(Y, *, madcoef=1.4815, rf=0.95, robscale=1):
    """Summarize univariate and bivariate outliers without producing plots.

    Parameters follow FSDA's ``unibiv`` routine. Rows containing nonfinite
    values are ignored for the affected variable or variable pair. The returned
    columns are observation index (zero-based), univariate flag count,
    bivariate flag count, and the sum of pairwise squared Mahalanobis distances.
    """
    data = np.asarray(Y, dtype=float)
    if data.ndim != 2 or data.shape[0] < 2 or data.shape[1] < 1:
        raise ValueError("Y must be a two-dimensional matrix with at least two rows")
    if not np.isfinite(madcoef) or madcoef <= 0:
        raise ValueError("madcoef must be finite and positive")
    if not np.isfinite(rf) or not 0 < rf < 1:
        raise ValueError("rf must lie strictly between zero and one")
    if not isinstance(robscale, (int, np.integer)) or robscale < 1:
        raise ValueError("robscale must be a positive integer")

    n, p = data.shape
    counts_uni = np.zeros(n, dtype=int)
    counts_biv = np.zeros(n, dtype=int)
    pseudo_md = np.zeros(n, dtype=float)
    cutoff_biv = chi2.ppf(rf, df=2)
    centers, scales = np.full(p, np.nan), np.full(p, np.nan)

    for j in range(p):
        valid = np.isfinite(data[:, j])
        if valid.sum() < 2:
            continue
        values = data[valid, j]
        centers[j], scales[j] = _robust_scale(values, float(madcoef))
        if scales[j] <= 0 or not np.isfinite(scales[j]):
            continue
        q25, q75 = np.percentile(values, [25, 75])
        spread = q75 - q25
        counts_uni[valid] += ((values < q25 - 1.5 * spread) |
                              (values > q75 + 1.5 * spread))

    for left in range(p):
        for right in range(left + 1, p):
            valid = np.isfinite(data[:, left]) & np.isfinite(data[:, right])
            if valid.sum() < 3 or scales[left] <= 0 or scales[right] <= 0:
                continue
            x, y = data[valid, left], data[valid, right]
            rho = _correlation(x, y, scales[left], scales[right], int(robscale))
            if not np.isfinite(rho):
                rho = 0.0
            rho = float(np.clip(rho, -0.999999, 0.999999))
            zx = (x - centers[left]) / scales[left]
            zy = (y - centers[right]) / scales[right]
            distance = (zx * zx - 2 * rho * zx * zy + zy * zy) / (1 - rho * rho)
            flagged = distance > cutoff_biv
            rows = np.flatnonzero(valid)
            counts_biv[rows] += flagged
            pseudo_md[rows] += distance

    return np.column_stack((np.arange(n), counts_uni, counts_biv, pseudo_md))
