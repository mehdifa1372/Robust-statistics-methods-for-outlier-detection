"""Select the Fourier cutoff minimizing estimated integrated-variance MSE."""
import numpy as np


def _lag_one_autocorrelation(values):
    centered = values - np.mean(values)
    denominator = float(centered @ centered)
    return float(centered[:-1] @ centered[1:] / denominator) if denominator > 0 else 0.0


def _integrated_quarticity(values):
    increments = np.diff(values)
    count = len(increments)
    return float(np.sum(increments ** 4) * count / (6 * np.pi))


def OptimalCuttingFrequency(x, t):
    """Estimate the optimal Fourier truncation for noisy diffusion data.

    The cutoff minimizes the estimated mean squared error of the Fourier
    integrated-variance estimator. Sparse increments provide realized
    variance and quarticity estimates; the noise moments are estimated from
    the original increments. ``t`` is accepted to match the source routine
    and is checked for length, although the cutoff formula depends on the
    observation count rather than the time values.

    Parameters
    ----------
    x : array_like
        Finite vector of observed values.
    t : array_like
        Finite observation times, one per value in ``x``.

    Returns
    -------
    int
        Positive integer Fourier cutoff minimizing the estimated MSE.
    """
    values = np.asarray(x, dtype=float).reshape(-1)
    times = np.asarray(t, dtype=float).reshape(-1)
    if values.size != times.size:
        raise ValueError("x and t must have the same length")
    if values.size < 8 or not np.isfinite(values).all() or not np.isfinite(times).all():
        raise ValueError("x and t must be finite vectors with at least eight observations")
    increments = np.diff(values)
    n = increments.size
    max_frequency = n // 2
    if max_frequency < 1:
        raise ValueError("at least four increments are required")

    step = 1
    upper_bound = 1.96 / np.sqrt(n)
    while True:
        sparse = values[::step]
        sparse_increments = np.diff(sparse)
        if sparse_increments.size < 3:
            raise ValueError("sparse sampling left too few increments to estimate autocorrelation")
        if _lag_one_autocorrelation(sparse_increments) >= upper_bound:
            break
        step += 1

    realized_variance = float(sparse_increments @ sparse_increments)
    quarticity = _integrated_quarticity(sparse)
    e2 = float((increments @ increments - realized_variance) / n)
    e4 = float((np.sum(increments ** 4) - 6 * e2 * realized_variance) / n)
    eta2 = e2 / 2
    eta4 = e4 / 2 - 3 * e2 ** 2 / 4
    alpha = e2 ** 2
    beta = 4 * eta4
    gamma = 8 * eta2 * realized_variance + alpha / 2 - 2 * eta4

    frequencies = np.arange(1, max_frequency + 1)
    truncation = np.minimum(n / 2, frequencies)
    h = 2 * np.pi / n
    r_dirichlet = np.ones(max_frequency, dtype=float)
    for s in range(1, int(np.ceil(np.max(truncation))) + 1):
        r_dirichlet += 2 * np.cos(s * h) * (s <= truncation)
    r_dirichlet /= 2 * truncation + 1

    bias = n * e2 * (1 - r_dirichlet)
    alpha_fe = alpha * (1 + r_dirichlet**2 - 2 * r_dirichlet)
    beta_fe = beta * (1 + r_dirichlet**2 - 2 * r_dirichlet)
    gamma_fe = (gamma + 4 * (eta4 + (e2 / 2) ** 2) * (2 * r_dirichlet - r_dirichlet**2)
                + 8 * np.pi * quarticity / (2 * truncation + 1))
    mse = 2 * quarticity * h + beta_fe * n + alpha_fe * n**2 + gamma_fe
    if not np.isfinite(mse).all():
        raise ValueError("estimated MSE is not finite for the supplied series")
    return int(np.argmin(mse) + 1)
