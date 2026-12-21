"""Expand contingency table frequencies into two categorical variables."""
import numpy as np

from ._common import Result


def crosstab2datamatrix(N, *, Lr=None, Lc=None):
    """Reconstruct row and column labels from a contingency table.

    Each cell count is expanded into that many observations. The first return
    value is an ``n x 2`` NumPy array. The second is a column-oriented
    ``Result`` mapping with the same observations. Labels default to 1-based
    numeric codes; supplied labels that all parse as numbers are returned as
    numeric values, otherwise they remain strings.
    """
    counts = np.asarray(N, dtype=float)
    if counts.ndim != 2 or counts.size == 0 or not np.isfinite(counts).all():
        raise ValueError("N must be a nonempty finite two-dimensional frequency table")
    if np.any(counts < 0) or np.any(counts != np.floor(counts)):
        raise ValueError("N must contain nonnegative integer frequencies")
    total_float = float(counts.sum())
    if total_float > np.iinfo(np.intp).max:
        raise ValueError("The expanded table is too large to represent in memory")
    total = int(total_float)
    rows, columns = counts.shape
    row_labels = list(range(1, rows + 1)) if Lr is None else list(Lr)
    col_labels = list(range(1, columns + 1)) if Lc is None else list(Lc)
    if len(row_labels) != rows or len(col_labels) != columns:
        raise ValueError("Lr and Lc must match the table's row and column counts")

    def numeric_labels(labels):
        try:
            values = np.asarray(labels, dtype=float)
            if np.isfinite(values).all():
                return values
        except (TypeError, ValueError):
            pass
        return np.asarray([str(value) for value in labels], dtype=object)

    row_values = numeric_labels(row_labels)
    col_values = numeric_labels(col_labels)
    index = np.repeat(np.arange(rows * columns), counts.astype(np.intp).ravel())
    row_index, col_index = np.divmod(index, columns)
    row_output, col_output = row_values[row_index], col_values[col_index]
    if row_output.dtype.kind in "fiu" and col_output.dtype.kind in "fiu":
        data = np.column_stack((row_output, col_output))
    else:
        data = np.empty((total, 2), dtype=object)
        data[:, 0], data[:, 1] = row_output, col_output
    table = Result(Var1=row_output.copy(), Var2=col_output.copy(),
                   columnNames=["Var1", "Var2"])
    return data, table
