"""Compute Gower similarities for quantitative and categorical data."""
import numpy as np


def _is_missing(value):
    if value is None:
        return True
    try:
        return not np.isfinite(value)
    except TypeError:
        return False


def GowerIndex(Y, l=None):
    """Return a pairwise Gower similarity matrix for mixed-type observations.

    Variable types are 1 for quantitative, 2 for asymmetric binary, and 3 for
    categorical data. If omitted, types are inferred from the observed values.
    Pairs use only variables observed in both rows; all-missing pairs are NaN.
    """
    data = np.asarray(Y, dtype=object)
    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError("Y must be a nonempty two-dimensional array")
    n, p = data.shape
    observed = np.vectorize(lambda v: not _is_missing(v), otypes=[bool])(data)
    if l is None:
        kinds = []
        for j in range(p):
            vals = data[observed[:, j], j]
            if vals.size == 0:
                raise ValueError(f"Column {j} has no observed values")
            unique = list(dict.fromkeys(vals.tolist()))
            numeric_values = all(isinstance(v, (int, float, np.integer, np.floating, bool, np.bool_)) for v in vals)
            if numeric_values and len(unique) == 2 and set(unique) == {0, 1}:
                kinds.append(2)
            elif numeric_values and len(unique) <= 20 and all(float(v).is_integer() for v in unique):
                kinds.append(3)
            elif numeric_values:
                kinds.append(1)
            else:
                kinds.append(3)
        kinds = np.asarray(kinds)
    else:
        kinds = np.asarray(l)
        if kinds.shape != (p,) or not np.all(np.isin(kinds, (1, 2, 3))):
            raise ValueError("l must contain one variable type (1, 2, or 3) per column")
    numeric = np.full(data.shape, np.nan, dtype=float)
    for j in range(p):
        if kinds[j] in (1, 2):
            for i in np.flatnonzero(observed[:, j]):
                try:
                    numeric[i, j] = float(data[i, j])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Column {j} must contain numeric values") from exc
        if kinds[j] == 2 and np.any(~np.isin(numeric[observed[:, j], j], (0, 1))):
            raise ValueError(f"Binary column {j} must contain only 0 and 1")
    ranges = np.zeros(p)
    for col in np.flatnonzero(kinds == 1):
        values = numeric[observed[:, col], col]
        ranges[col] = values.max() - values.min()
    result = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(i, n):
            common = observed[i] & observed[j]
            numerator = 0.0
            denominator = 0
            for col in np.flatnonzero(common):
                kind = kinds[col]
                if kind == 1:
                    similarity = 1.0 if ranges[col] == 0 else 1.0 - abs(numeric[i, col] - numeric[j, col]) / ranges[col]
                    numerator += similarity
                    denominator += 1
                elif kind == 2:
                    if numeric[i, col] == 0 and numeric[j, col] == 0:
                        continue
                    numerator += float(numeric[i, col] == numeric[j, col])
                    denominator += 1
                else:
                    numerator += float(data[i, col] == data[j, col])
                    denominator += 1
            if denominator:
                result[i, j] = result[j, i] = numerator / denominator
    return result
