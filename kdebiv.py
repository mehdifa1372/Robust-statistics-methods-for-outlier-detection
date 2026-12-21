"""Evaluate a bivariate kernel density estimate without plotting."""

import numpy as np

from .bwe import bwe
from ._common import integer, matrix


def kdebiv(X, *, XI=None, pdfmethod="fsda", grid_size=30, chunk_size=2048):
    """Estimate a bivariate density and return ``(density, points, bandwidth)``.

    ``pdfmethod='fsda'`` uses the product of normal kernels and the FSDA
    bandwidth selector independently in each dimension. With no ``XI``,
    density is returned on a regular ``grid_size`` by ``grid_size`` grid;
    otherwise it is evaluated at the supplied two-column points. Plotting
    options and the unrelated histogram smoothing method are omitted.
    """
    data = matrix(X, "X")
    if data.shape[1] != 2 or data.shape[0] < 2:
        raise ValueError("X must contain at least two observations in two columns")
    if not isinstance(pdfmethod, str) or pdfmethod.lower() != "fsda":
        raise ValueError("pdfmethod must be 'fsda'")
    grid_size = integer(grid_size, "grid_size", minimum=2)
    chunk_size = integer(chunk_size, "chunk_size")

    bandwidth = np.asarray([bwe(data[:, 0]), bwe(data[:, 1])], dtype=float)
    if not np.isfinite(bandwidth).all() or np.any(bandwidth <= 0):
        raise ValueError("the bandwidth selector returned a nonpositive value")
    if XI is None:
        x1 = np.linspace(data[:, 0].min(), data[:, 0].max(), grid_size)
        x2 = np.linspace(data[:, 1].min(), data[:, 1].max(), grid_size)
        gx1, gx2 = np.meshgrid(x1, x2)
        points = np.column_stack((gx1.ravel(), gx2.ravel()))
    else:
        points = np.asarray(XI, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError("XI must be a finite two-column matrix")

    density = np.empty(points.shape[0], dtype=float)
    normalizer = 1.0 / (2.0 * np.pi * bandwidth[0] * bandwidth[1] * data.shape[0])
    for start in range(0, len(points), chunk_size):
        query = points[start:start + chunk_size]
        z1 = (query[:, None, 0] - data[None, :, 0]) / bandwidth[0]
        z2 = (query[:, None, 1] - data[None, :, 1]) / bandwidth[1]
        density[start:start + len(query)] = normalizer * np.exp(-0.5 * (z1 * z1 + z2 * z2)).sum(axis=1)
    return density, points, bandwidth
