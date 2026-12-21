"""Apply determinant and within-group shape restrictions to eigenvalues."""
import numpy as np

from .restreigen import restreigen


def restrdeter(eigenvalues, niini, restr, tol=1e-8, userepmat=False):
    """Restrict determinants of group covariance matrices.

    ``eigenvalues`` is a ``(variables, groups)`` matrix. A scalar ``restr``
    bounds the determinant ratio; a two-value ``(volume, shape)`` input also
    bounds each group's within-shape eigenvalue ratio. ``niini`` supplies
    nonnegative group weights. ``tol`` and ``userepmat`` are accepted for
    FSDA call compatibility; the NumPy implementation uses vectorized
    operations directly.
    """
    values = np.asarray(eigenvalues, dtype=float)
    sizes = np.asarray(niini, dtype=float).reshape(-1)
    if values.ndim != 2 or min(values.shape) == 0:
        raise ValueError("eigenvalues must be a nonempty variables-by-groups matrix")
    variables, groups = values.shape
    if sizes.shape != (groups,) or not np.isfinite(sizes).all() or np.any(sizes < 0) or sizes.sum() <= 0:
        raise ValueError("niini must contain one nonnegative weight per group with positive total")
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("eigenvalues must be finite and nonnegative")
    tol = float(tol)
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")
    if not isinstance(userepmat, (bool, np.bool_)):
        raise ValueError("userepmat must be boolean")
    limits = np.asarray(restr, dtype=float).reshape(-1)
    if limits.size not in (1, 2) or np.isnan(limits).any() or np.any(limits < 1):
        raise ValueError("restr must be a value >= 1 or a pair of values >= 1")
    volume_limit = float(limits[0])
    shape_limit = float(limits[1]) if limits.size == 2 else 1e10

    restricted = values.copy()
    restricted[restricted < 1e-15] = 0
    for j in range(groups):
        column = restricted[:, j:j + 1]
        restricted[:, j] = restreigen(column, [1.0], shape_limit)[:, 0]

    geometric = np.ones(groups)
    for j in range(groups):
        column = restricted[:, j]
        positive = column > 0
        if np.all(positive):
            geometric[j] = np.exp(np.mean(np.log(column)))
            restricted[:, j] = column / geometric[j]
        else:
            geometric[j] = 1.0
    volume_root = np.mean(restricted, axis=0) * geometric
    volume_root[~np.isfinite(volume_root)] = 0
    restricted_volumes = restreigen(volume_root[None, :], sizes,
                                    volume_limit ** (1 / variables))[0]
    restricted[restricted == 0] = 1
    return restricted * restricted_volumes[None, :]
