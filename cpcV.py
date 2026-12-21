"""Update a shared clustering orientation for components with different shapes."""
import numpy as np

from ._common import integer


def cpcV(lmdc, GAMc, Omega2D, Wk, wk, pa):
    """Iteratively update common principal components under unequal shapes.

    Parameters
    ----------
    lmdc : array-like, shape (k,)
        Positive component volume roots.
    GAMc : array-like, shape (p, k)
        Positive diagonal shape values for each component.
    Omega2D : array-like, shape (p, p)
        Initial common orientation matrix.
    Wk : array-like, shape (p, p, k)
        Component matrices used by the orientation update.
    wk : array-like, shape (k,)
        Component weights used by the orientation update.
    pa : mapping or object
        Must provide ``p``, ``K`` (or ``k``), ``maxiterR`` and ``tol``.

    Returns
    -------
    tuple of ndarray
        ``(Omega, Omega2D)`` where ``Omega`` repeats the updated orientation
        for every component.
    """
    def field(name, *alternatives):
        for key in (name,) + alternatives:
            if hasattr(pa, "get") and key in pa:
                return pa[key]
            if hasattr(pa, key):
                return getattr(pa, key)
        raise ValueError(f"pa must provide {name}")

    p, k = int(field("p")), int(field("K", "k"))
    maxiter = integer(field("maxiterR"), "maxiterR")
    tol = float(field("tol"))
    if p < 1 or k < 1 or not np.isfinite(tol) or tol <= 0:
        raise ValueError("p, K, and tol must be positive")
    volume = np.asarray(lmdc, dtype=float).reshape(-1)
    shapes = np.asarray(GAMc, dtype=float)
    orientation = np.asarray(Omega2D, dtype=float)
    matrices = np.asarray(Wk, dtype=float)
    weights = np.asarray(wk, dtype=float).reshape(-1)
    if volume.shape != (k,) or shapes.shape != (p, k) or weights.shape != (k,):
        raise ValueError("lmdc, GAMc, and wk have inconsistent dimensions")
    if orientation.shape != (p, p) or matrices.shape != (p, p, k):
        raise ValueError("Omega2D and Wk have inconsistent dimensions")
    if (not np.isfinite(volume).all() or np.any(volume <= 0)
            or not np.isfinite(shapes).all() or np.any(shapes <= 0)
            or not np.isfinite(orientation).all() or not np.isfinite(matrices).all()
            or not np.isfinite(weights).all() or np.any(weights < 0)):
        raise ValueError("Inputs must be finite; lmdc and GAMc positive, wk nonnegative")
    initial = orientation.copy()
    previous = None
    difference = np.inf
    for _ in range(maxiter):
        fmat = np.zeros((p, p), dtype=float)
        for j in range(k):
            inv_shape = 1.0 / shapes[:, j]
            fmat += (np.diag(inv_shape) @ orientation.T @ matrices[:, :, j] / volume[j]
                     - weights[j] * volume[j] ** (-1.0 / p)
                     * np.diag(inv_shape) @ orientation.T)
        u, _, vh = np.linalg.svd(fmat, full_matrices=False)
        # The source update uses the right singular vectors times the left.
        orientation = vh.T @ u
        current = np.abs(orientation).reshape(-1)
        if previous is not None:
            difference = float(np.sum((current - previous) ** 2) / p)
            if difference <= tol:
                break
        previous = current

    if p > 2:
        joined = np.column_stack((initial, orientation))
        with np.errstate(invalid="ignore", divide="ignore"):
            correlations = np.corrcoef(joined, rowvar=False)[:p, p:]
        correlations = np.nan_to_num(np.abs(correlations), nan=0.0)
        best_columns = np.argmax(correlations, axis=1)
        if not np.array_equal(np.sort(best_columns), np.arange(p)):
            remaining = correlations.copy()
            assignment = []
            for _ in range(p):
                row, col = np.unravel_index(np.argmax(remaining), remaining.shape)
                assignment.append((row, col))
                remaining[row, :] = -np.inf
                remaining[:, col] = -np.inf
            best_columns = np.asarray([col for _, col in sorted(assignment)])
        orientation = orientation[:, best_columns]

    return np.repeat(orientation[:, :, None], k, axis=2), orientation
