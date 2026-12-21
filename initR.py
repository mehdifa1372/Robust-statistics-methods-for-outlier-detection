"""Initialize determinant roots and a common covariance orientation for GPCM."""
import numpy as np


def initR(SigmaB, niini, pa):
    """Initialize component volume roots and a pooled principal orientation.

    Parameters
    ----------
    SigmaB : array-like, shape (p, p, k)
        Unconstrained component covariance matrices.
    niini : array-like, shape (k,)
        Component sizes or weights.
    pa : mapping or object
        Provides ``p``, ``K`` (or ``k``), and ``pars``.

    Returns
    -------
    tuple of ndarray
        ``(lmd, Omega, Omega2D)`` with the shared orientation replicated in
        ``Omega``.
    """
    def field(name, *alternatives):
        for key in (name,) + alternatives:
            if hasattr(pa, "get") and key in pa:
                return pa[key]
            if hasattr(pa, key):
                return getattr(pa, key)
        raise ValueError(f"pa must provide {name}")

    p, k = int(field("p")), int(field("K", "k"))
    model = str(field("pars")).upper()
    covariance = np.asarray(SigmaB, dtype=float)
    sizes = np.asarray(niini, dtype=float).reshape(-1)
    if p < 1 or k < 1 or covariance.shape != (p, p, k) or sizes.shape != (k,):
        raise ValueError("SigmaB and niini must agree with pa.p and pa.K")
    if not np.isfinite(covariance).all() or not np.isfinite(sizes).all() or np.any(sizes < 0) or sizes.sum() <= 0:
        raise ValueError("SigmaB and niini must be finite, with nonnegative sizes and positive total")
    lmd = np.ones(k)
    if model[0] == "V":
        for j in range(k):
            sign, logdet = np.linalg.slogdet(covariance[:, :, j])
            if sign <= 0:
                raise ValueError("Variable volume initialization requires positive definite covariance matrices")
            lmd[j] = np.exp(logdet / p)
    pooled = np.zeros((p, p))
    for j in range(k):
        pooled += sizes[j] / sizes.sum() / lmd[j] * covariance[:, :, j]
    pooled = (pooled + pooled.T) / 2
    if not np.isfinite(pooled).all():
        omega2d = np.eye(p)
    else:
        _, vectors = np.linalg.eigh(pooled)
        omega2d = vectors[:, ::-1]
    return lmd, np.repeat(omega2d[:, :, None], k, axis=2), omega2d
