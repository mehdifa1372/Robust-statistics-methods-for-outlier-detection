"""Compute a power-divergence test of independence for categorical data."""
import numpy as np
from scipy.stats import chi2


def _is_missing(value):
    if value is None:
        return True
    try:
        return bool(np.isnan(value))
    except (TypeError, ValueError):
        return False


def CressieRead(N, *, la=2 / 3, datamatrix=False):
    """Return the Cressie–Read statistic and chi-square reference p-value.

    ``N`` is a nonnegative contingency table by default. Set ``datamatrix``
    to true to build a table from the two categorical columns of the input.
    """
    values = np.asarray(N)
    if datamatrix:
        if values.ndim != 2 or values.shape[1] != 2:
            raise ValueError("datamatrix input must have exactly two columns")
        valid = np.array([not any(_is_missing(x) for x in row) for row in values])
        records = values[valid]
        if records.shape[0] == 0:
            raise ValueError("datamatrix must contain at least one complete row")
        _, row_ids = np.unique(records[:, 0], return_inverse=True)
        _, col_ids = np.unique(records[:, 1], return_inverse=True)
        table = np.zeros((row_ids.max() + 1, col_ids.max() + 1), dtype=float)
        np.add.at(table, (row_ids, col_ids), 1)
    else:
        table = np.asarray(N, dtype=float)
        if table.ndim != 2 or not table.size:
            raise ValueError("N must be a nonempty two-dimensional contingency table")
        if not np.isfinite(table).all() or np.any(table < 0):
            raise ValueError("N must contain finite nonnegative frequencies")
    try:
        lam = float(la)
    except (TypeError, ValueError) as exc:
        raise ValueError("la must be a finite scalar") from exc
    if not np.isfinite(lam):
        raise ValueError("la must be finite")
    total = float(table.sum())
    if total <= 0:
        raise ValueError("N must have a positive total frequency")
    row_sums, col_sums = table.sum(axis=1), table.sum(axis=0)
    active_rows, active_cols = row_sums > 0, col_sums > 0
    table = table[np.ix_(active_rows, active_cols)]
    if min(table.shape) < 2:
        raise ValueError("N must contain at least two nonempty row and column categories")
    expected = table.sum(axis=1, keepdims=True) @ table.sum(axis=0, keepdims=True) / total
    positive = table > 0
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        if abs(lam) < 1e-13:
            statistic = 2 * np.sum(table[positive] * np.log(table[positive] / expected[positive]))
        elif abs(lam + 1) < 1e-13:
            statistic = 2 * np.sum(expected[positive] * np.log(expected[positive] / table[positive]))
        else:
            statistic = 2 / (lam * (lam + 1)) * np.sum(
                table[positive] * ((table[positive] / expected[positive])**lam - 1))
    df = (table.shape[0] - 1) * (table.shape[1] - 1)
    return float(statistic), float(chi2.sf(statistic, df))
