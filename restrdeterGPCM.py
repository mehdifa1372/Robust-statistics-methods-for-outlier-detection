"""Apply determinant constraints to Gaussian parsimonious mixture components."""
import numpy as np

from .restreigen import restreigen


def restrdeterGPCM(GAM, OMG, SigmaB, niini, pa):
    """Compute component volume roots under the GPCM determinant constraint.

    Parameters
    ----------
    GAM : array-like, shape (p, k)
        Constrained diagonal shape values.
    OMG : array-like, shape (p, p, k)
        Component orientation matrices.
    SigmaB : array-like, shape (p, p, k)
        Unconstrained component covariance matrices.
    niini : array-like, shape (k,)
        Component sizes or weights.
    pa : mapping or object
        Must provide ``p``, ``K`` (or ``k``), and ``cdet``.

    Returns
    -------
    ndarray, shape (k,)
        Restricted component volume roots. Their maximum-to-minimum ratio
        is bounded by ``cdet ** (1 / p)``.
    """
    def field(name, *alternatives):
        for key in (name,) + alternatives:
            if hasattr(pa, "get") and key in pa:
                return pa[key]
            if hasattr(pa, key):
                return getattr(pa, key)
        raise ValueError(f"pa must provide {name}")

    p, k = int(field("p")), int(field("K", "k"))
    determinant_ratio = float(field("cdet"))
    shapes = np.asarray(GAM, dtype=float)
    rotations = np.asarray(OMG, dtype=float)
    covariances = np.asarray(SigmaB, dtype=float)
    sizes = np.asarray(niini, dtype=float).reshape(-1)
    if p < 1 or k < 1 or not np.isfinite(determinant_ratio) or determinant_ratio < 1:
        raise ValueError("p and K must be positive, and cdet must be finite and at least one")
    if shapes.shape != (p, k) or rotations.shape != (p, p, k) or covariances.shape != (p, p, k):
        raise ValueError("GAM, OMG, and SigmaB have inconsistent dimensions")
    if sizes.shape != (k,) or not np.isfinite(sizes).all() or np.any(sizes < 0) or sizes.sum() <= 0:
        raise ValueError("niini must contain finite nonnegative sizes with positive sum")
    if (not np.isfinite(shapes).all() or np.any(shapes <= 0)
            or not np.isfinite(rotations).all() or not np.isfinite(covariances).all()):
        raise ValueError("GAM, OMG, and SigmaB must contain finite values; GAM must be positive")
    volumes = np.empty(k)
    for j in range(k):
        projected = rotations[:, :, j].T @ covariances[:, :, j] @ rotations[:, :, j]
        volumes[j] = np.sum(np.diag(projected) / shapes[:, j]) / p
    if np.any(volumes < 0):
        raise ValueError("Projected covariance volumes must be nonnegative")
    return restreigen(volumes[None, :], sizes, determinant_ratio ** (1.0 / p)).reshape(-1)
