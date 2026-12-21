"""Compute a robust measure of skewness from a univariate sample."""
import numpy as np


def medcouple(z, mcm=0, wmm=0):
    """Return the medcouple or a quantile-based skewness approximation.

    Nonfinite observations are ignored. ``mcm=0`` and ``mcm=1`` compute the
    medcouple from its pairwise kernel; ``mcm=2`` uses octiles and ``mcm=3``
    uses quartiles. The pairwise method is quadratic in sample size.
    ``wmm`` is accepted for call compatibility and does not affect the
    pairwise calculation.
    """
    values = np.asarray(z, dtype=float)
    if values.ndim == 2 and values.shape[1] != 1:
        raise ValueError("z must be a one-dimensional array or a column vector")
    if values.ndim > 2:
        raise ValueError("z must be a one-dimensional array or a column vector")
    values = values.reshape(-1)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("z must contain at least one finite observation")
    if isinstance(mcm, bool) or int(mcm) != mcm or int(mcm) not in (0, 1, 2, 3):
        raise ValueError("mcm must be 0, 1, 2, or 3")
    if isinstance(wmm, bool) or int(wmm) != wmm or int(wmm) not in (0, 1, 2):
        raise ValueError("wmm must be 0, 1, or 2")
    mcm = int(mcm)
    if mcm == 2:
        q1, median, q3 = np.quantile(values, [.125, .5, .875])
        denominator = q3 - q1
        return float(((q3 - median) - (median - q1)) / denominator) if denominator else float("nan")
    if mcm == 3:
        q1, median, q3 = np.quantile(values, [.25, .5, .75])
        denominator = q3 - q1
        return float(((q3 - median) - (median - q1)) / denominator) if denominator else float("nan")

    median = float(np.median(values))
    lower = values[values <= median]
    upper = values[values >= median]
    kernels = []
    # Limit temporary allocation while retaining the exact pairwise median.
    chunk_size = max(1, min(256, 2_000_000 // max(1, upper.size)))
    for start in range(0, lower.size, chunk_size):
        low = lower[start:start + chunk_size, None]
        den = upper[None, :] - low
        num = (upper[None, :] - median) - (median - low)
        valid = den != 0
        kernels.append(num[valid] / den[valid])
    if not kernels or not any(part.size for part in kernels):
        return float("nan")
    return float(np.median(np.concatenate(kernels)))
