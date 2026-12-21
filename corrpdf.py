"""Evaluate the sampling density of Pearson's correlation coefficient."""
import numpy as np
from scipy.special import gammaln


def corrpdf(r, rho, n):
    """Return the approximate density of sample correlation ``r``.

    The observations are assumed to be drawn from a bivariate normal
    population with correlation ``rho``. The FSDA approximation uses the
    gamma-function form for ``n < 120`` and its large-sample form otherwise.
    Inputs follow NumPy broadcasting rules; values outside ``[-1, 1]`` have
    density zero. Sample sizes must be integers of at least three and
    ``rho`` must be strictly between -1 and 1.
    """
    try:
        sample_r, population_rho, sample_size = np.broadcast_arrays(
            np.asarray(r, dtype=float), np.asarray(rho, dtype=float), np.asarray(n, dtype=float))
    except ValueError as exc:
        raise ValueError("r, rho, and n must be scalars or broadcast-compatible arrays") from exc
    if not np.isfinite(sample_r).all() or not np.isfinite(population_rho).all() or not np.isfinite(sample_size).all():
        raise ValueError("r, rho, and n must be finite")
    if np.any(sample_size < 3) or np.any(sample_size != np.floor(sample_size)):
        raise ValueError("n must contain integer sample sizes of at least 3")
    if np.any(np.abs(population_rho) >= 1):
        raise ValueError("rho must lie strictly between -1 and 1")

    density = np.zeros(sample_r.shape, dtype=float)
    inside = np.abs(sample_r) <= 1
    if not np.any(inside):
        return density.item() if density.ndim == 0 else density
    rr = sample_r[inside]
    rh = population_rho[inside]
    nn = sample_size[inside]
    correction = 1 + (rh * rr + 1) / (4 * (2 * nn - 1)) + 9 * (rh * rr + 1) ** 2 / (16 * (2 * nn - 1) * (2 * nn + 1))
    log_density = ((nn - 1) / 2) * np.log1p(-(rh * rh))
    log_density += ((nn - 4) / 2) * np.log1p(-(rr * rr))
    log_density -= (nn - 1.5) * np.log1p(-(rh * rr))
    log_density += np.log(nn - 2) - 0.5 * np.log(2 * np.pi)
    small = nn < 120
    log_density[small] += gammaln(nn[small] - 1) - gammaln(nn[small] - 0.5)
    log_density[~small] -= 0.5 * np.log(nn[~small])
    with np.errstate(divide="ignore", invalid="ignore"):
        log_density += np.log(correction)
        values = np.exp(log_density)
    values[~np.isfinite(values)] = 0.0
    density[inside] = values
    return density.item() if density.ndim == 0 else density
