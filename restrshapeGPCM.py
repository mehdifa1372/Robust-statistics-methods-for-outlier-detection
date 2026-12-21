"""Apply shape constraints to Gaussian parsimonious mixture components."""
import numpy as np

from ._common import integer
from .restreigen import restreigen


def restrshapeGPCM(lmd, Omega, SigmaB, niini, pa):
    """Compute constrained component shape spectra for a GPCM model.

    The second character of ``pa['pars']`` selects varying (``V``), equal
    (``E``), or identity (``I``) shapes. Varying shapes satisfy both the
    within-component ``shw`` and between-component ``shb`` ratio limits.

    Parameters
    ----------
    lmd : array-like, shape (k,)
        Component determinant roots, or NaN values to derive from ``SigmaB``.
    Omega : array-like, shape (p, p, k)
        Component orientation matrices.
    SigmaB : array-like, shape (p, p, k)
        Unconstrained component covariance matrices.
    niini : array-like, shape (k,)
        Component sizes or weights.
    pa : mapping or object
        Provides ``p``, ``K`` (or ``k``), ``pars``, ``shw``, ``shb``,
        ``zerotol``, ``maxiterS``, and ``tol``.

    Returns
    -------
    ndarray, shape (p, k)
        Constrained diagonal shape values with unit product in each column.
    """
    def field(name, *alternatives, default=None):
        for key in (name,) + alternatives:
            if hasattr(pa, "get") and key in pa:
                return pa[key]
            if hasattr(pa, key):
                return getattr(pa, key)
        if default is not None:
            return default
        raise ValueError(f"pa must provide {name}")

    p, k = integer(field("p"), "p"), integer(field("K", "k"), "K")
    model = str(field("pars")).upper()
    if len(model) != 3 or model not in {
        "VVE", "EVE", "VVV", "EVV", "VEE", "EEE", "VEV", "EEV",
        "VVI", "EVI", "VEI", "EEI", "VII", "EII",
    }:
        raise ValueError("pars must be one of the supported three-character GPCM models")
    covariance = np.asarray(SigmaB, dtype=float)
    rotation = np.asarray(Omega, dtype=float)
    sizes = np.asarray(niini, dtype=float).reshape(-1)
    volumes = np.asarray(lmd, dtype=float).reshape(-1).copy()
    if covariance.shape != (p, p, k) or rotation.shape != (p, p, k):
        raise ValueError("SigmaB and Omega must have shape (p, p, K)")
    if sizes.shape != (k,) or not np.isfinite(sizes).all() or np.any(sizes < 0) or sizes.sum() <= 0:
        raise ValueError("niini must contain finite nonnegative sizes with positive sum")
    if volumes.shape != (k,) or np.isinf(volumes).any():
        raise ValueError("lmd must have K entries, each finite or NaN")
    if not np.isfinite(covariance).all() or not np.isfinite(rotation).all():
        raise ValueError("SigmaB and Omega must contain finite values")

    if model[1] == "I":
        return np.ones((p, k))

    shw = float(field("shw"))
    shb = float(field("shb", default=shw))
    zero_tol = float(field("zerotol", default=1e-12))
    if not np.isfinite(shw) or shw < 1 or not np.isfinite(shb) or shb < 1:
        raise ValueError("shw and shb must be finite and at least one")
    if not np.isfinite(zero_tol) or zero_tol < 0:
        raise ValueError("zerotol must be finite and nonnegative")

    if np.isnan(volumes).any():
        for j in range(k):
            sign, logdet = np.linalg.slogdet(covariance[:, :, j])
            if sign <= 0:
                raise ValueError("Cannot derive a positive determinant root from SigmaB")
            volumes[j] = np.exp(logdet / p)
    if np.any(volumes <= 0):
        raise ValueError("lmd must contain positive determinant roots")

    lam_gamma = np.empty((p, k))
    for j in range(k):
        projected = rotation[:, :, j].T @ covariance[:, :, j] @ rotation[:, :, j]
        lam_gamma[:, j] = np.diag((projected + projected.T) / 2)
    lam_gamma = np.maximum(lam_gamma, 0.0)

    if model[1] == "E":
        pooled = np.zeros((p, p))
        for j in range(k):
            component = (sizes[j] / sizes.sum() / volumes[j]
                         * rotation[:, :, j].T @ covariance[:, :, j] @ rotation[:, :, j])
            if not np.isfinite(component).all():
                component = np.zeros((p, p))
            pooled += component
        pooled_values = restreigen(np.diag(pooled)[:, None], [1.0], shw).reshape(-1)
        scale = float(np.prod(pooled_values) ** (1.0 / p))
        if scale == 0:
            scale = 1.0
        pooled_values = pooled_values / scale
        pooled_values[pooled_values == 0] = 1.0
        return np.repeat(pooled_values[:, None], k, axis=1)

    maxiter = integer(field("maxiterS", default=100), "maxiterS")
    tol = float(field("tol", default=1e-5))
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")
    constrained = np.column_stack([
        restreigen(lam_gamma[:, j:j + 1], [1.0], shw).reshape(-1)
        for j in range(k)
    ])
    difference = np.inf
    for _ in range(maxiter):
        normalized = constrained.copy()
        determinants = np.prod(normalized, axis=0) ** (1.0 / p)
        determinants[determinants == 0] = 1.0
        normalized /= determinants[None, :]
        normalized[normalized == 0] = 1.0

        sorted_values = np.empty_like(normalized)
        order = np.empty((p, k), dtype=int)
        for j in range(k):
            order[:, j] = np.argsort(-normalized[:, j], kind="stable")
            sorted_values[:, j] = normalized[order[:, j], j]
        restricted_sorted = np.vstack([
            restreigen(sorted_values[i:i + 1, :], sizes, shb).reshape(-1)
            for i in range(p)
        ])
        updated = np.empty_like(constrained)
        for j in range(k):
            updated[order[:, j], j] = restricted_sorted[:, j]
        denominator = float(np.sum(constrained**2))
        difference = (float(np.sum((updated - constrained) ** 2) / denominator)
                      if denominator > 0 else 0.0)
        constrained = updated
        if difference <= tol:
            break
    return constrained
