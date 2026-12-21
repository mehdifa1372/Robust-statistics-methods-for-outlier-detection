"""Transpose a two-dimensional table so rows become columns."""
import numpy as np


def rows2varsFS(table):
    """Transpose a two-dimensional array or table-like object."""
    if hasattr(table, "transpose") and hasattr(table, "columns"):
        return table.transpose()
    values = np.asarray(table)
    if values.ndim != 2:
        raise ValueError("table must be two-dimensional")
    return values.T.copy()
