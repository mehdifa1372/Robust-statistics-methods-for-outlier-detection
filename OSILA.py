"""Select an order statistic from a large vector using random sampling."""
import numpy as np
from scipy.stats import norm


def OSILA(X, k, alpha=0.99, n=None, *, rng=None):
    """Return the one-based ``k``-th order statistic of ``X``.

    The randomized OSILA search narrows the rank interval using a sample of
    size ``n``. If ``n`` is omitted, its dimension is chosen from the sample
    size, requested rank, and confidence level ``alpha``. Supply a NumPy
    ``Generator`` as ``rng`` to make the sample selection reproducible.
    """
    values = np.asarray(X)
    if (values.ndim != 1 or values.size == 0 or np.iscomplexobj(values)
            or not np.issubdtype(values.dtype, np.number)
            or not np.all(np.isfinite(values))):
        raise ValueError("X must be a nonempty finite real vector")
    if isinstance(k, (bool, np.bool_)) or not np.isscalar(k) or not np.isfinite(k) or int(k) != k:
        raise ValueError("k must be an integer")
    N = values.size
    k = int(k)
    if k < 1 or k > N:
        raise ValueError("k must be between 1 and the length of X")
    if (isinstance(alpha, (bool, np.bool_)) or not np.isscalar(alpha)
            or not np.isfinite(alpha) or not 0 < alpha < 1):
        raise ValueError("alpha must be a finite confidence level in (0, 1)")
    if k == 1:
        return np.min(values).item()
    if k == N:
        return np.max(values).item()
    if N <= 3:
        return np.partition(values, k - 1)[k - 1].item()

    z_alpha = float(norm.ppf(alpha))
    if n is None or np.asarray(n).size == 0 or (np.isscalar(n) and n == 0):
        n = _optimal_dimension(N, k, z_alpha)
    if isinstance(n, (bool, np.bool_)) or not np.isscalar(n) or not np.isfinite(n) or int(n) != n:
        raise ValueError("n must be an integer between 1 and the length of X")
    n = int(n)
    if n < 1 or n > N:
        raise ValueError("n must be an integer between 1 and the length of X")
    if rng is None:
        rng = np.random.default_rng()
    elif not isinstance(rng, np.random.Generator):
        raise ValueError("rng must be a numpy.random.Generator")

    j0 = min(max(round((n + 1) * k / (N + 1)), 1), n)
    coin = rng.choice(N, size=n, replace=False)
    coin_sorted = np.sort(values[coin])
    x0 = coin_sorted[j0 - 1]
    k0 = int(np.count_nonzero(values <= x0))
    if k0 == k:
        return x0.item()

    if k0 > k:
        lower, upper = -np.inf, x0
        while True:
            j0 = _find_j0_down(k0, j0, k, z_alpha)
            x0 = coin_sorted[j0 - 1]
            k0 = int(np.count_nonzero(values <= x0))
            if k0 <= k:
                lower = x0
                break
            upper = x0
            if j0 == 1:
                lower = -np.inf
                break
    else:
        lower, upper = x0, np.inf
        while True:
            if j0 == n:
                upper = np.inf
                break
            increment = _find_j0_up(N, n, k0, j0, k, z_alpha)
            j0 = min(j0 + increment, n)
            x0 = coin_sorted[j0 - 1]
            k0 = int(np.count_nonzero(values <= x0))
            if k0 >= k:
                upper = x0
                break
            lower = x0
            if j0 == n:
                upper = np.inf
                break

    in_interval = values[(values >= lower) & (values <= upper)]
    rank = k - int(np.count_nonzero(values < lower)) - 1
    return np.partition(in_interval, rank)[rank].item()


def _find_j0_down(k0, j0, k, z_alpha):
    A = k0 / j0
    B2 = z_alpha**2 * (k0 * (k0 - j0)) / (j0**2 * (j0 + 1))
    a = -A**2 - B2
    b = B2 * j0 + 2 * A * k
    c = -k**2
    discriminant = max(b**2 - 4 * a * c, 0.0)
    root = (-b + np.sqrt(discriminant)) / (2 * a)
    return max(min(int(np.floor(root)), j0 - 1), 1)


def _find_j0_up(N, n, k0, j0, k, z_alpha):
    A = (N - k0 + 1) / (n - j0 + 1)
    B2 = z_alpha**2 * (N - k0 + 1) * (N - k0 - n + j0) / (
        (n - j0 + 1) ** 2 * (n - j0 + 2)
    )
    a = A**2 + B2
    b = 2 * A * (k0 - k) - n * B2 + j0 * B2 - B2
    c = (k0 - k) ** 2
    discriminant = max(b**2 - 4 * a * c, 0.0)
    root = (-b + np.sqrt(discriminant)) / (2 * a)
    return max(min(int(np.ceil(root)), n - j0), 1)


def _optimal_dimension(N, k, z_alpha):
    adjusted_k = N - 1 if k == N else k
    A = np.sqrt((2 * adjusted_k / np.pi) * (N - adjusted_k + 1) / (N + 1))
    B = z_alpha / 4
    a = 2 * A * B * (adjusted_k**-0.5 + (N - adjusted_k)**-0.5)
    b = A + B * adjusted_k**0.5 - B * adjusted_k**-0.5 + B * (N - adjusted_k)**0.5
    c, d, e = 0.0, 0.0, -2.0 * N
    p = (8 * a * c - 3 * b**2) / (8 * a**2)
    q = 12 * a * e - 3 * b * d + c**2
    s = 27 * a * d**2 - 72 * a * c * e + 27 * b**2 * e - 9 * b * c * d + 2 * c**3
    S = (8 * a**2 * d - 4 * a * b * c + b**3) / (8 * a**3)
    radicand = max(s**2 - 4 * q**3, 0.0)
    delta0 = (s + np.sqrt(radicand)) / 2
    delta0 = np.copysign(abs(delta0)**(1 / 3), delta0)
    if delta0 == 0:
        delta0 = np.copysign(np.finfo(float).eps, s if s else 1.0)
    Q = 0.5 * np.sqrt(max(-(2 / 3) * p + (delta0 + q / delta0) / (3 * a), 0.0))
    if Q == 0:
        return max(1, min(N, int(round(np.sqrt(N)))))
    b4a = -b / (4 * a)
    qps = max(-4 * Q**2 - 2 * p + S / Q, 0.0)
    r1 = b4a - Q + 0.5 * np.sqrt(qps)
    if not np.isfinite(r1) or r1 == 0:
        return max(1, min(N, int(round(np.sqrt(N)))))
    return max(1, min(N, int(round(N / r1**2))))
