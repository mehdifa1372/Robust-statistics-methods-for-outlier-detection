"""Compute correspondence analysis for a contingency table."""
import numpy as np

from ._common import Result, integer


def CorAna(N, *, k=2, Lr=None, Lc=None, datamatrix=False, Sup=None):
    """Compute correspondence analysis coordinates and inertia diagnostics.

    ``N`` is a nonnegative contingency table. With ``datamatrix=True``, the
    first two columns of ``N`` are treated as categorical observations and
    converted to a contingency table. ``Lr`` and ``Lc`` optionally label its
    rows and columns. This numerical implementation returns the analysis
    results without creating plots or tables. ``Sup`` may select rows and/or
    columns to treat as supplementary units. Each selector is a sequence of
    zero-based indices or matching labels, for example ``Sup={"r": [0]}``.
    Supplementary units are projected onto the active solution and excluded
    from the fitted contingency table.
    """
    raw = np.asarray(N)
    if datamatrix:
        if raw.ndim != 2 or raw.shape[1] < 2 or raw.shape[0] == 0:
            raise ValueError("datamatrix input must have at least two columns and one row")
        records = raw[:, :2]
        complete = np.array([not any(_is_missing(value) for value in row) for row in records])
        records = records[complete]
        if records.size == 0:
            raise ValueError("datamatrix contains no complete rows")
        try:
            rows, row_codes = np.unique(records[:, 0], return_inverse=True)
            columns, col_codes = np.unique(records[:, 1], return_inverse=True)
        except TypeError as exc:
            raise ValueError("Categorical values in each datamatrix column must be mutually comparable") from exc
        table = np.zeros((rows.size, columns.size), dtype=float)
        np.add.at(table, (row_codes, col_codes), 1)
        if Lr is None:
            Lr = rows.tolist()
        if Lc is None:
            Lc = columns.tolist()
    else:
        try:
            table = np.asarray(N, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("N must be a numeric contingency table") from exc

    if (table.ndim != 2 or min(table.shape) < 2 or not np.isfinite(table).all()
            or np.any(table < 0) or table.sum() <= 0):
        raise ValueError("N must be a finite nonnegative contingency table of size at least 2-by-2")
    full_rows, full_cols = table.shape
    all_row_labels = _labels(Lr, full_rows, "r")
    all_col_labels = _labels(Lc, full_cols, "c")
    if Sup is None:
        Sup = {}
    if not isinstance(Sup, dict) or set(Sup) - {"r", "c"}:
        raise ValueError("Sup must be a mapping with optional 'r' and 'c' selectors")
    supplementary_rows = _unit_indices(Sup.get("r"), all_row_labels, "row")
    supplementary_cols = _unit_indices(Sup.get("c"), all_col_labels, "column")
    active_rows = np.setdiff1d(np.arange(full_rows), supplementary_rows)
    active_cols = np.setdiff1d(np.arange(full_cols), supplementary_cols)
    if active_rows.size < 2 or active_cols.size < 2:
        raise ValueError("At least two active rows and columns must remain")
    supplementary_row_counts = table[np.ix_(supplementary_rows, active_cols)]
    supplementary_col_counts = table[np.ix_(active_rows, supplementary_cols)]
    table = table[np.ix_(active_rows, active_cols)]
    row_labels = [all_row_labels[index] for index in active_rows]
    col_labels = [all_col_labels[index] for index in active_cols]
    row_labels_sup = [all_row_labels[index] for index in supplementary_rows]
    col_labels_sup = [all_col_labels[index] for index in supplementary_cols]
    row_totals, col_totals = table.sum(axis=1), table.sum(axis=0)
    if np.any(row_totals == 0) or np.any(col_totals == 0):
        raise ValueError("Every row and column must have a positive marginal total")
    if (supplementary_rows.size and np.any(supplementary_row_counts.sum(axis=1) == 0)
            or supplementary_cols.size and np.any(supplementary_col_counts.sum(axis=0) == 0)):
        raise ValueError("Every supplementary row and column must have a positive active total")
    k = integer(k, "k")
    n, (i_count, j_count) = float(table.sum()), table.shape
    row_mass, col_mass = row_totals / n, col_totals / n
    probability = table / n
    expected = np.outer(row_mass, col_mass) * n
    row_profiles = table / row_totals[:, None]
    col_profiles = table / col_totals[None, :]
    standardized_residuals = (
        probability - np.outer(row_mass, col_mass)
    ) / np.sqrt(np.outer(row_mass, col_mass))

    dimensions = min(i_count - 1, j_count - 1)
    u, singular, vt = np.linalg.svd(standardized_residuals, full_matrices=False)
    u, singular, v = u[:, :dimensions], singular[:dimensions], vt[:dimensions].T
    eigenvalues = singular**2
    total_inertia = float(np.sum(standardized_residuals**2))
    explained = np.zeros(dimensions)
    if total_inertia > 0:
        explained = eigenvalues / total_inertia
    inertia_explained = np.column_stack((
        singular,
        eigenvalues,
        explained,
        np.cumsum(explained),
    ))

    rows_sta = u / np.sqrt(row_mass)[:, None]
    cols_sta = v / np.sqrt(col_mass)[:, None]
    rows_pri = rows_sta * singular
    cols_pri = cols_sta * singular
    rows_sym = rows_sta * np.sqrt(singular)
    cols_sym = cols_sta * np.sqrt(singular)
    inertia_rows = row_mass * np.sum(rows_pri**2, axis=1)
    inertia_cols = col_mass * np.sum(cols_pri**2, axis=1)
    point_rows = row_mass[:, None] * rows_sta**2
    point_cols = col_mass[:, None] * cols_sta**2
    dim_rows = np.divide(
        row_mass[:, None] * rows_pri**2, inertia_rows[:, None],
        out=np.zeros_like(rows_pri), where=inertia_rows[:, None] > 0,
    )
    dim_cols = np.divide(
        col_mass[:, None] * cols_pri**2, inertia_cols[:, None],
        out=np.zeros_like(cols_pri), where=inertia_cols[:, None] > 0,
    )
    chi_square = n * total_inertia
    cramer_v = np.sqrt(chi_square / (n * (min(i_count, j_count) - 1)))

    result = Result(
        Lr=row_labels, Lc=col_labels, N=table.copy(), I=i_count, J=j_count, n=n,
        Nhat=expected, P=probability, r=row_mass, Dr=np.diag(row_mass),
        c=col_mass, Dc=np.diag(col_mass), ProfilesRows=row_profiles,
        ProfilesCols=col_profiles, K=dimensions, k=k,
        Residuals=standardized_residuals, TotalInertia=total_inertia,
        Chi2stat=chi_square, CramerV=float(cramer_v),
        InertiaExplained=inertia_explained, RowsPri=rows_pri, ColsPri=cols_pri,
        RowsSta=rows_sta, ColsSta=cols_sta, RowsSym=rows_sym, ColsSym=cols_sym,
        InertiaRows=np.column_stack((inertia_rows, _relative(inertia_rows, total_inertia))),
        InertiaCols=np.column_stack((inertia_cols, _relative(inertia_cols, total_inertia))),
        Point2InertiaRows=point_rows, Point2InertiaCols=point_cols,
        Dim2InertiaRows=dim_rows, Dim2InertiaCols=dim_cols,
        cumsumDim2InertiaRows=np.cumsum(dim_rows, axis=1),
        cumsumDim2InertiaCols=np.cumsum(dim_cols, axis=1),
        sqrtDim2InertiaRows=np.sign(rows_pri) * np.sqrt(dim_rows),
        sqrtDim2InertiaCols=np.sign(cols_pri) * np.sqrt(dim_cols),
        LrSup=row_labels_sup, LcSup=col_labels_sup,
    )
    if supplementary_rows.size:
        profiles = supplementary_row_counts / supplementary_row_counts.sum(axis=1, keepdims=True)
        pri = profiles @ cols_sta
        result.update(
            SupRowsN=supplementary_row_counts,
            RowsPriSup=pri,
            RowsStaSup=_divide_axes(pri, singular),
            RowsSymSup=_divide_axes(pri, np.sqrt(singular)),
        )
    if supplementary_cols.size:
        profiles = supplementary_col_counts / supplementary_col_counts.sum(axis=0, keepdims=True)
        pri = profiles.T @ rows_sta
        result.update(
            SupColsN=supplementary_col_counts,
            ColsPriSup=pri,
            ColsStaSup=_divide_axes(pri, singular),
            ColsSymSup=_divide_axes(pri, np.sqrt(singular)),
        )
    return result


def _labels(labels, count, prefix):
    if labels is None or len(labels) == 0:
        return [f"{prefix}{index + 1}" for index in range(count)]
    result = list(labels)
    if len(result) != count:
        raise ValueError(f"{prefix} labels must have length {count}")
    return result


def _relative(values, total):
    return values / total if total > 0 else np.zeros_like(values)


def _unit_indices(selector, labels, name):
    if selector is None:
        return np.empty(0, dtype=int)
    if isinstance(selector, (str, bytes)) or np.isscalar(selector):
        selector = [selector]
    else:
        selector = list(selector)
    if not selector:
        return np.empty(0, dtype=int)
    if all(isinstance(value, (str, bytes)) for value in selector):
        indices = []
        for value in selector:
            try:
                indices.append(labels.index(value))
            except ValueError as exc:
                raise ValueError(f"Unknown supplementary {name} label: {value!r}") from exc
        result = np.asarray(indices, dtype=int)
    else:
        try:
            numeric = np.asarray(selector, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Supplementary {name} selectors must be labels or integer indices") from exc
        if (numeric.ndim != 1 or not np.isfinite(numeric).all()
                or np.any(numeric != np.floor(numeric))):
            raise ValueError(f"Supplementary {name} indices must be finite integers")
        result = numeric.astype(int)
        if np.any(result < 0) or np.any(result >= len(labels)):
            raise ValueError(f"Supplementary {name} indices are out of range")
    if np.unique(result).size != result.size:
        raise ValueError(f"Supplementary {name} selectors must be unique")
    return result


def _divide_axes(coordinates, values):
    return np.divide(
        coordinates, values[None, :], out=np.zeros_like(coordinates),
        where=values[None, :] > np.finfo(float).eps,
    )


def _is_missing(value):
    if value is None:
        return True
    try:
        return bool(np.isnan(value))
    except (TypeError, ValueError):
        return False
