"""Prepare pairwise Gaussian component parameters for overlap calculations."""
import numpy as np


def ComputePars(v, k, Pi, Mu, S=None, S05=None, Sinv=None, detS=None):
    """Compute relative covariance spectra and mean offsets for components.

    Parameters
    ----------
    v : int
        Number of variables.
    k : int
        Number of mixture components.
    Pi : array-like, shape (k,)
        Positive mixing proportions summing to one.
    Mu : array-like, shape (k, v)
        Component means.
    S : array-like, shape (v, v, k), optional
        Component covariance matrices. Required when precomputed matrices
        ``S05``, ``Sinv``, and ``detS`` are not all supplied.
    S05 : array-like, optional
        Component covariance square roots.
    Sinv : array-like, optional
        Component covariance inverses.
    detS : array-like, optional
        Component covariance determinants.

    Returns
    -------
    tuple of ndarray
        ``(li, di, const1)``. The first two arrays have shape ``(k, k, v)``
        and contain eigenvalues and transformed mean offsets for each ordered
        component pair. ``const1`` contains the pairwise log prior and
        determinant terms.
    """
    v, k = _positive_integer(v, "v"), _positive_integer(k, "k")
    proportions = np.asarray(Pi, dtype=float).reshape(-1)
    means = np.asarray(Mu, dtype=float)
    if proportions.shape != (k,) or means.shape != (k, v):
        raise ValueError("Pi and Mu must have shapes (k,) and (k, v)")
    if (not np.isfinite(proportions).all() or np.any(proportions <= 0)
            or not np.isclose(proportions.sum(), 1.0, rtol=1e-8, atol=1e-10)):
        raise ValueError("Pi must contain positive proportions summing to one")
    if not np.isfinite(means).all():
        raise ValueError("Mu must contain only finite values")

    if S05 is None or Sinv is None or detS is None:
        if S is None:
            raise ValueError("S is required unless S05, Sinv, and detS are all supplied")
        covariances = np.asarray(S, dtype=float)
        if covariances.shape != (v, v, k) or not np.isfinite(covariances).all():
            raise ValueError("S must be a finite array with shape (v, v, k)")
        roots = np.empty_like(covariances)
        inverses = np.empty_like(covariances)
        determinants = np.empty(k)
        for component in range(k):
            covariance = (covariances[:, :, component] + covariances[:, :, component].T) / 2
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            if np.any(eigenvalues <= 0):
                raise ValueError("Each covariance matrix must be positive definite")
            roots[:, :, component] = (eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.T
            inverses[:, :, component] = (eigenvectors * (1.0 / eigenvalues)) @ eigenvectors.T
            determinants[component] = float(np.prod(eigenvalues))
    else:
        roots = np.asarray(S05, dtype=float)
        inverses = np.asarray(Sinv, dtype=float)
        determinants = np.asarray(detS, dtype=float).reshape(-1)
        if roots.shape != (v, v, k) or inverses.shape != (v, v, k) or determinants.shape != (k,):
            raise ValueError("S05, Sinv, and detS have inconsistent dimensions")
        if (not np.isfinite(roots).all() or not np.isfinite(inverses).all()
                or not np.isfinite(determinants).all() or np.any(determinants <= 0)):
            raise ValueError("Precomputed roots and inverses must be finite and detS positive")

    li = np.zeros((k, k, v))
    di = np.zeros((k, k, v))
    const1 = np.zeros((k, k))
    for i in range(k - 1):
        for j in range(i + 1, k):
            for source, target in ((i, j), (j, i)):
                root = roots[:, :, source]
                relative = root @ inverses[:, :, target] @ root
                relative = (relative + relative.T) / 2
                values, vectors = np.linalg.eigh(relative)
                if np.any(values <= 0):
                    raise ValueError("Relative covariance matrices must be positive definite")
                mean_difference = means[source] - means[target]
                standardized = inverses[:, :, source] @ root @ mean_difference
                li[source, target, :] = values
                di[source, target, :] = vectors.T @ standardized
            const1[i, j] = np.log((proportions[j] / proportions[i]) ** 2
                                   * determinants[i] / determinants[j])
            const1[j, i] = -const1[i, j]
    return li, di, const1


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise ValueError(f"{name} must be a positive integer")
    if not np.isfinite(value) or int(value) != value or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)
