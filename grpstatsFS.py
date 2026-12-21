"""Compute grouped numerical summaries in a variable-by-statistic table."""
from collections.abc import Callable, Mapping

import numpy as np
from scipy.stats import skew, t

from .medcouple import medcouple


_DEFAULT_STATS = ("mean", "median", "std", "MAD", "skewness", "medcouple")


def grpstatsFS(TBL, groupvars=None, whichstats=None, *, data_vars=None,
               var_names=None, alpha=0.05, output_format="flat"):
    """Summarize numeric columns, optionally within categorical groups.

    ``TBL`` may be a pandas DataFrame, a mapping of column names to arrays,
    or a two-dimensional numeric array. Group and data variable selectors
    are column names for named input and zero-based indices for arrays.
    The result is a pandas DataFrame with measured variables as rows. With
    groups, columns have group and statistic levels. ``whichstats`` supports
    mean, median, sample standard deviation, sample variance, scaled MAD,
    skewness, medcouple, minimum, maximum, sum, count, and mean confidence
    limits (``meanci``). Plotting options are intentionally omitted.
    """
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError("grpstatsFS requires pandas to return its table result") from exc

    if isinstance(TBL, pd.DataFrame):
        frame = TBL.copy()
        named = True
    elif isinstance(TBL, Mapping):
        frame = pd.DataFrame(TBL)
        named = True
    else:
        values = np.asarray(TBL)
        if values.ndim == 1:
            values = values[:, None]
        if values.ndim != 2 or not values.size:
            raise ValueError("TBL must be a nonempty table or two-dimensional array")
        frame = pd.DataFrame(values, columns=[f"x{i}" for i in range(values.shape[1])])
        named = False

    if frame.shape[0] == 0:
        raise ValueError("TBL must contain at least one observation")
    ncols = frame.shape[1]
    columns = list(frame.columns)

    def select(selector, default, name):
        if selector is None or (isinstance(selector, (list, tuple)) and len(selector) == 0):
            return list(default)
        if isinstance(selector, np.ndarray) and selector.ndim == 1 and selector.size == 0:
            return list(default)
        raw = [selector] if isinstance(selector, (str, int, np.integer)) else list(selector)
        selected = []
        for value in raw:
            if named and value in columns:
                idx = columns.index(value)
            elif not named and isinstance(value, (int, np.integer)) and 0 <= int(value) < ncols:
                idx = int(value)
            else:
                raise ValueError(f"{name} contains an unknown column: {value!r}")
            col = columns[idx]
            if col not in selected:
                selected.append(col)
        return selected

    groups = select(groupvars, (), "groupvars")
    if data_vars is None:
        variables = [col for col in columns if col not in groups and pd.api.types.is_numeric_dtype(frame[col])]
    else:
        variables = select(data_vars, (), "data_vars")
        if any(col in groups for col in variables):
            raise ValueError("data_vars cannot include grouping columns")
        if any(not pd.api.types.is_numeric_dtype(frame[col]) for col in variables):
            raise ValueError("data_vars must select numeric columns")
    if not variables:
        raise ValueError("No numeric data columns were selected")

    if whichstats is None:
        stats = list(_DEFAULT_STATS)
    elif isinstance(whichstats, (str, Callable)):
        stats = [whichstats]
    else:
        stats = list(whichstats)
        if not stats:
            stats = list(_DEFAULT_STATS)
    names = [getattr(s, "__name__", str(s)).lstrip("@") for s in stats]
    canonical = {"mad": "MAD", "meanci": "meanci", "mean": "mean", "median": "median",
                 "std": "std", "var": "var", "skewness": "skewness", "medcouple": "medcouple",
                 "min": "min", "max": "max", "sum": "sum", "count": "count"}
    normalized = []
    for stat, name in zip(stats, names):
        key = name.lower()
        if callable(stat):
            normalized.append((name, stat))
        elif key in canonical:
            normalized.append((canonical[key], canonical[key]))
        else:
            raise ValueError(f"Unsupported statistic: {name}")
    names = [name for name, _ in normalized]
    out_names = [part for name in names for part in (("meanCIinf", "meanCIsup") if name == "meanci" else (name,))]
    if var_names is not None:
        var_names = list(var_names)
        if len(var_names) != len(out_names):
            raise ValueError("var_names must match the number of output statistic columns")
        out_names = [str(value) for value in var_names]
    alpha = float(alpha)
    if not np.isfinite(alpha) or not 0 <= alpha < 1:
        raise ValueError("alpha must be in [0, 1)")
    if output_format not in {"flat", "nested"}:
        raise ValueError("output_format must be 'flat' or 'nested'")

    if groups:
        grouped = list(frame.groupby(groups, sort=False, dropna=False, observed=True))
    else:
        grouped = [((), frame)]
    rows = []
    for variable in variables:
        result = []
        for group_key, subset in grouped:
            values = subset[variable].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            for _, stat in normalized:
                if values.size == 0:
                    result.extend([np.nan, np.nan] if stat == "meanci" else [np.nan])
                    continue
                if callable(stat):
                    result.append(float(stat(values)))
                elif stat == "mean":
                    result.append(float(np.mean(values)))
                elif stat == "median":
                    result.append(float(np.median(values)))
                elif stat == "std":
                    result.append(float(np.std(values, ddof=1)) if values.size > 1 else np.nan)
                elif stat == "var":
                    result.append(float(np.var(values, ddof=1)) if values.size > 1 else np.nan)
                elif stat == "MAD":
                    result.append(float(np.median(np.abs(values - np.median(values))) / 0.6744897501960817))
                elif stat == "skewness":
                    result.append(float(skew(values, bias=False)) if values.size > 2 else np.nan)
                elif stat == "medcouple":
                    result.append(medcouple(values))
                elif stat == "min":
                    result.append(float(np.min(values)))
                elif stat == "max":
                    result.append(float(np.max(values)))
                elif stat == "sum":
                    result.append(float(np.sum(values)))
                elif stat == "count":
                    result.append(int(values.size))
                else:
                    mean = float(np.mean(values))
                    half = float(t.ppf(1 - alpha / 2, values.size - 1) * np.std(values, ddof=1) / np.sqrt(values.size)) if values.size > 1 else np.nan
                    result.extend((mean - half, mean + half))
        rows.append(result)

    if groups:
        group_labels = [key if isinstance(key, tuple) else (key,) for key, _ in grouped]
        tuples = [(group_labels[g], label) for g in range(len(grouped)) for label in out_names]
        flat_tuples = [("_".join(map(str, key)), label) for key, label in tuples]
        if output_format == "nested":
            column_index = pd.MultiIndex.from_tuples(tuples, names=["group", "statistic"])
        else:
            column_index = pd.Index([f"{group}_{stat}" for group, stat in flat_tuples], name="statistic")
    else:
        column_index = pd.Index(out_names, name="statistic")
    return pd.DataFrame(rows, index=pd.Index(variables, name="variable"), columns=column_index)
