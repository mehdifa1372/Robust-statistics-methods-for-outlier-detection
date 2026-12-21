"""Update the shared component orientation for an equal-shape GPCM model."""
import numpy as np


def cpcE(lmdc, SigmaB, niini, pa):
    """Find the common orientation from a size-weighted pooled covariance.

    Parameters
    ----------
    lmdc : array-like, shape (k,)
        Positive component volume roots.
    SigmaB : array-like, shape (p, p, k)
        Component covariance matrices.
    niini : array-like, shape (k,)
        Component sizes or weights.
    pa : mapping or object
        Must provide ``p`` and ``K`` (or ``k``).

    Returns
    -------
    tuple of ndarray
        ``(Omega, Omega2D)`` where ``Omega`` repeats the shared eigenvector
        matrix for all components and ``Omega2D`` is that matrix.
    """
    def field(name, *alternatives):
        for key in (name,) + alternatives:
            if hasattr(pa, "get") and key in pa:
                return pa[key]
            if hasattr(pa, key):
                return getattr(pa, key)
        raise ValueError(f"pa must provide {name}")

    p = int(field("p"))
    k = int(field("K", "k"))
    volumes = np.asarray(lmdc, dtype=float).reshape(-1)
    covariances = np.asarray(SigmaB, dtype=float)
    sizes = np.asarray(niini, dtype=float).reshape(-1)
    if p < 1 or k < 1 or volumes.shape != (k,) or sizes.shape != (k,):
        raise ValueError("p, K, lmdc, and niini have inconsistent dimensions")
    if covariances.shape != (p, p, k):
        raise ValueError("SigmaB must have shape (p, p, K)")
    if not np.isfinite(volumes).all() or np.any(volumes <= 0):
        raise ValueError("lmdc must contain finite positive values")
    if not np.isfinite(sizes).all() or np.any(sizes < 0) or sizes.sum() <= 0:
        raise ValueError("niini must contain finite nonnegative sizes with positive sum")
    if not np.isfinite(covariances).all():
        raise ValueError("SigmaB must contain only finite values")
    pooled = np.zeros((p, p), dtype=float)
    for j in range(k):
        pooled += (sizes[j] / sizes.sum() / volumes[j]) * covariances[:, :, j]
    pooled = (pooled + pooled.T) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(pooled)
    if np.min(eigenvalues) < -1e-10 * max(1.0, np.max(np.abs(eigenvalues))):
        raise ValueError("The pooled covariance must be positive semidefinite")
    omega2d = eigenvectors[:, ::-1]
    omega = np.repeat(omega2d[:, :, None], k, axis=2)
    return omega, omega2d
