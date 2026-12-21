"""Summarize missingness patterns and per-variable distribution statistics."""
from collections import Counter

import numpy as np

from ._common import Result


def mdpattern(Y, *, Lc=None):
    """Return missing-data patterns and univariate missingness summaries.

    Patterns are ordered by decreasing frequency, then by their observed
    indicator pattern, matching the tabular output of FSDA's routine. Pattern
    columns are ordered by increasing missing count. No plots are produced.

    The result is a pair of :class:`Result` mappings. ``Mispat`` contains
    ``NrowsWithPattern``, one boolean column per variable (``True`` means
    observed), and ``NvarWithMis``; its final row contains totals. ``tMisAndOut``
    contains mean, median, sample standard deviation, scaled MAD, missing
    count/percentage, and lower/upper Tukey outlier counts per variable.
    """
    data = np.asarray(Y, dtype=float)
    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] == 0 or np.isinf(data).any():
        raise ValueError("Y must be a nonempty numeric matrix that may contain NaNs but not infinities")
    n, p = data.shape
    if Lc is None:
        labels = [f"Y{j + 1}" for j in range(p)]
    else:
        labels = [str(label) for label in Lc]
        if len(labels) != p:
            raise ValueError("Lc must contain one label for each column of Y")
        if len(set(labels)) != len(labels):
            raise ValueError("Lc labels must be unique")

    missing = np.isnan(data)
    missing_counts = missing.sum(axis=0)
    column_order = np.argsort(missing_counts, kind="stable")
    counts = Counter(tuple(row) for row in (~missing[:, column_order]).tolist())
    patterns = sorted(counts, key=lambda pattern: (-counts[pattern], tuple(not v for v in pattern)))
    pattern_counts = np.asarray([counts[pattern] for pattern in patterns], dtype=int)
    observed = np.asarray(patterns, dtype=bool).reshape(-1, p)

    # Include a final aggregate row as in the original table output.
    mispat = Result(NrowsWithPattern=np.r_[pattern_counts, n],
                    NvarWithMis=np.r_[(~observed).sum(axis=1), missing_counts.sum()],
                    rowNames=[f"Pattern{i + 1}" for i in range(len(patterns))] + ["totPatOrMis"])
    for j, source_j in enumerate(column_order):
        mispat[labels[source_j]] = np.r_[observed[:, j], missing_counts[source_j]].astype(int)
    mispat.columnOrder = [labels[j] for j in column_order]

    summaries = {name: [] for name in
                 ("Mean", "Median", "Stdev", "MAD", "Count_miss", "Perc_miss", "outInf", "outSup")}
    for j in range(p):
        values = data[~missing[:, j], j]
        if values.size:
            q1, q3 = np.quantile(values, [0.25, 0.75])
            iqr = q3 - q1
            summaries["Mean"].append(float(values.mean()))
            summaries["Median"].append(float(np.median(values)))
            summaries["Stdev"].append(float(values.std(ddof=1)) if values.size > 1 else 0.0)
            median = np.median(values)
            summaries["MAD"].append(float(1.4826 * np.median(np.abs(values - median))))
            summaries["outInf"].append(int(np.sum(values < q1 - 1.5 * iqr)))
            summaries["outSup"].append(int(np.sum(values > q3 + 1.5 * iqr)))
        else:
            for name in ("Mean", "Median", "Stdev", "MAD"):
                summaries[name].append(np.nan)
            summaries["outInf"].append(0)
            summaries["outSup"].append(0)
        summaries["Count_miss"].append(int(missing_counts[j]))
        summaries["Perc_miss"].append(float(100 * missing_counts[j] / n))
    tmisandout = Result(**{key: np.asarray(value) for key, value in summaries.items()})
    tmisandout.rowNames = labels
    tmisandout.columnOrder = list(summaries)
    return mispat, tmisandout
