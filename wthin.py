"""Thin observations according to an estimated univariate or bivariate density."""
import numpy as np

from .bwe import bwe
from .rthin import rthin


def wthin(X, *, retainby="comp2one", bandwidth=None, random_state=None):
    """Estimate density-based retention probabilities and thin the input rows.

    Parameters
    ----------
    X : array_like
        A finite vector or an ``(n, 1)`` or ``(n, 2)`` observation array.
    retainby : {"comp2one", "inverse"}, default="comp2one"
        Use ``1 - density / max(density)`` or the normalized inverse density
        as the retention probability.
    bandwidth : float or array_like, optional
        Positive Gaussian-kernel bandwidth, scalar or one value per column.
        By default, robust Scott bandwidths are estimated by :func:`bwe`.
    random_state : int, Generator, optional
        Seed or NumPy generator used for independent Bernoulli retention.

    Returns
    -------
    weights : ndarray of bool
        True for retained rows.
    probabilities : ndarray
        Estimated retention probabilities for each input row.
    retained : ndarray
        Retained observations, preserving the input's vector or matrix shape.
    density : ndarray
        Estimated density at each observation.
    """
    values = np.asarray(X, dtype=float)
    was_vector = values.ndim == 1
    if was_vector:
        values = values[:, None]
    if (values.ndim != 2 or values.shape[0] < 2 or values.shape[1] not in (1, 2)
            or not np.isfinite(values).all()):
        raise ValueError("X must be a finite vector or a matrix with one or two columns")
    if retainby not in ("comp2one", "inverse"):
        raise ValueError("retainby must be 'comp2one' or 'inverse'")
    dimension = values.shape[1]
    if bandwidth is None:
        bandwidth = np.atleast_1d(bwe(values))
    else:
        bandwidth = np.asarray(bandwidth, dtype=float)
        if bandwidth.ndim == 0:
            bandwidth = np.repeat(bandwidth, dimension)
        if (bandwidth.shape != (dimension,) or not np.isfinite(bandwidth).all()
                or np.any(bandwidth <= 0)):
            raise ValueError("bandwidth must be positive and scalar or match the columns of X")
    # Evaluate a product Gaussian kernel in bounded-size blocks so the
    # temporary distance array stays manageable for large inputs.
    scaled = values / bandwidth
    normalizer = (2 * np.pi) ** (dimension / 2) * np.prod(bandwidth) * len(values)
    density = np.empty(len(values))
    block_size = max(1, min(512, 2_000_000 // len(values)))
    for start in range(0, len(values), block_size):
        stop = min(start + block_size, len(values))
        delta = scaled[start:stop, None, :] - scaled[None, :, :]
        squared = np.einsum("ijk,ijk->ij", delta, delta)
        density[start:stop] = np.exp(-0.5 * squared).sum(axis=1) / normalizer
    density = np.maximum(density, 1e-15)
    if retainby == "comp2one":
        probabilities = 1.0 - density / density.max()
    else:
        inverse = 1.0 / density
        probabilities = inverse / inverse.max()
    retained, indices = rthin(values, probabilities, random_state=random_state)
    weights = np.zeros(values.shape[0], dtype=bool)
    weights[indices] = True
    if was_vector:
        retained = retained[:, 0]
    return weights, probabilities, retained, density
