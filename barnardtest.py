"""Compute Barnard's unconditional exact test for a 2-by-2 table."""
import numpy as np
from scipy.stats import binom


def barnardtest(N, *, resolution=0.001, datamatrix=False):
    """Return Barnard's two-sided unconditional p-value.

    ``N`` is a nonnegative integer 2-by-2 frequency table. With
    ``datamatrix=True``, its first two columns are treated as categorical
    observations and converted to a table. The nuisance success probability
    is maximized over ``[0, 1]`` on a grid with step ``resolution``.
    """
    resolution = float(resolution)
    if not np.isfinite(resolution) or resolution <= 0 or resolution > 1:
        raise ValueError("resolution must be finite and in (0, 1]")
    if not isinstance(datamatrix, (bool, np.bool_)):
        raise ValueError("datamatrix must be boolean")
    raw = np.asarray(N)
    if datamatrix:
        if raw.ndim != 2 or raw.shape[1] < 2 or raw.shape[0] == 0:
            raise ValueError("With datamatrix=True, N must have at least two columns and one row")
        values = raw[:, :2].ravel()
        for value in values:
            if value is None:
                raise ValueError("The first two data columns cannot contain missing values")
            try:
                missing = bool(np.isnan(value))
            except (TypeError, ValueError):
                missing = False
            if missing:
                raise ValueError("The first two data columns cannot contain missing values")
        rows, row_codes = np.unique(raw[:, 0], return_inverse=True)
        columns, col_codes = np.unique(raw[:, 1], return_inverse=True)
        if rows.size != 2 or columns.size != 2:
            raise ValueError("The first two data columns must each contain exactly two categories")
        table = np.zeros((2, 2), dtype=np.int64)
        np.add.at(table, (row_codes, col_codes), 1)
    else:
        try:
            table_float = np.asarray(N, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("N must be a numeric 2-by-2 contingency table") from exc
        if table_float.shape != (2, 2) or not np.isfinite(table_float).all():
            raise ValueError("N must be a finite 2-by-2 contingency table")
        if np.any(table_float < 0) or np.any(table_float != np.floor(table_float)):
            raise ValueError("N must contain nonnegative integer frequencies")
        table = table_float.astype(np.int64)

    a, b, c, d = (int(x) for x in table.ravel())
    c1, c2 = a + c, b + d
    total = c1 + c2
    if c1 == 0 or c2 == 0:
        raise ValueError("Both table columns must have positive totals")
    observed_pooled = (a + b) / total
    observed_den = observed_pooled * (1 - observed_pooled) * (1 / c1 + 1 / c2)
    if observed_den > 0:
        observed_score = abs(a / c1 - b / c2) / np.sqrt(observed_den)
    else:
        observed_score = 0.0

    i = np.arange(c1 + 1, dtype=float)[:, None]
    j = np.arange(c2 + 1, dtype=float)[None, :]
    pooled = (i + j) / total
    denominator = pooled * (1 - pooled) * (1 / c1 + 1 / c2)
    scores = np.full((c1 + 1, c2 + 1), -np.inf, dtype=float)
    valid = denominator > 0
    scores[valid] = np.abs(i / c1 - j / c2)[valid] / np.sqrt(denominator[valid])
    extreme = scores >= observed_score

    grid = np.arange(int(np.floor(1.0 / resolution + 1e-12)) + 1) * resolution
    grid = grid[grid <= 1.0 + 1e-12]
    grid = np.minimum(grid, 1.0)
    states = (c1 + 1) * (c2 + 1)
    batch_size = max(1, min(grid.size, 2_000_000 // states))
    maximum = 0.0
    successes1, successes2 = np.arange(c1 + 1), np.arange(c2 + 1)
    for start in range(0, grid.size, batch_size):
        probabilities = grid[start:start + batch_size]
        pmf1 = binom.pmf(successes1[None, :], c1, probabilities[:, None])
        pmf2 = binom.pmf(successes2[None, :], c2, probabilities[:, None])
        joint = pmf1[:, :, None] * pmf2[:, None, :]
        tail = np.sum(joint * extreme[None, :, :], axis=(1, 2))
        maximum = max(maximum, float(np.max(tail)))
    return min(1.0, maximum)
