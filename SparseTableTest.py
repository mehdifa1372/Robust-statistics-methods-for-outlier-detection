"""Test sparse contingency tables by analyzing collapsed two-by-two tables."""
import numpy as np
from scipy.stats import fisher_exact

from ._common import Result
from .CressieRead import CressieRead
from .barnardtest import barnardtest


def SparseTableTest(N, *, testname=1, threshold=2, alpha=0.01, datamatrix=False):
    """Test independence in a sparse contingency table.

    For each cell above ``threshold``, the function forms the corresponding
    collapsed 2-by-2 table and computes a Fisher, Barnard, or Cressie-Read
    p-value. It returns the per-cell p-values and Bonferroni and Sidak
    decisions.

    Parameters follow FSDA's ``testname``, ``threshold``, ``alpha`` and
    ``datamatrix`` options. ``testname`` is ``"fisher"``, ``"barnard"``, or
    a numeric Cressie-Read lambda (default 1, the Pearson chi-square test).
    """
    raw = np.asarray(N)
    if datamatrix:
        if raw.ndim != 2 or raw.shape[1] < 2 or raw.shape[0] == 0:
            raise ValueError("datamatrix input must have at least two columns and one row")
        records = raw[:, :2]
        keep = np.array([not any(_missing(x) for x in row) for row in records])
        records = records[keep]
        if not len(records):
            raise ValueError("datamatrix contains no complete rows")
        _, row_ids = np.unique(records[:, 0], return_inverse=True)
        _, col_ids = np.unique(records[:, 1], return_inverse=True)
        table = np.zeros((row_ids.max() + 1, col_ids.max() + 1), dtype=float)
        np.add.at(table, (row_ids, col_ids), 1)
    else:
        try:
            table = np.asarray(N, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("N must be a numeric contingency table") from exc
    if (table.ndim != 2 or min(table.shape) < 2 or not np.isfinite(table).all()
            or np.any(table < 0) or table.sum() <= 0):
        raise ValueError("N must be a finite nonnegative table of size at least 2-by-2")
    if isinstance(threshold, (bool, np.bool_)) or int(threshold) != threshold or threshold < 0:
        raise ValueError("threshold must be a nonnegative integer")
    alpha = float(alpha)
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    if isinstance(testname, str):
        method = testname.lower()
        if method not in ("fisher", "barnard"):
            raise ValueError("testname must be 'fisher', 'barnard', or a numeric lambda")
        if np.any(table != np.floor(table)):
            raise ValueError("Exact tests require integer cell counts")
    else:
        method = "power"
        try:
            lam = float(testname)
        except (TypeError, ValueError) as exc:
            raise ValueError("testname must be 'fisher', 'barnard', or a numeric lambda") from exc
        if not np.isfinite(lam):
            raise ValueError("Cressie-Read lambda must be finite")

    rows, columns = table.shape
    row_totals, col_totals = table.sum(axis=1), table.sum(axis=0)
    total = float(table.sum())
    pvalues = np.full(table.shape, np.inf)
    for i in range(rows):
        for j in range(columns):
            cell = table[i, j]
            if cell <= threshold:
                continue
            collapsed = np.array([
                [cell, row_totals[i] - cell],
                [col_totals[j] - cell, total - row_totals[i] - col_totals[j] + cell],
            ])
            if min(collapsed.sum(axis=0).min(), collapsed.sum(axis=1).min()) <= 0:
                pvalue = 1.0
            elif method == "fisher":
                pvalue = fisher_exact(collapsed, alternative="two-sided").pvalue
            elif method == "barnard":
                pvalue = barnardtest(collapsed)
            else:
                _, pvalue = CressieRead(collapsed, la=lam)
            pvalues[i, j] = pvalue

    comparisons = int(np.count_nonzero(table > threshold))
    if comparisons:
        bonferroni = alpha / comparisons
        sidak = -np.expm1(np.log1p(-alpha) / comparisons)
        rejected_bonf = pvalues < bonferroni
        rejected_sidak = pvalues < sidak
    else:
        bonferroni = sidak = np.nan
        rejected_bonf = np.zeros(table.shape, dtype=bool)
        rejected_sidak = np.zeros(table.shape, dtype=bool)
    return Result(
        RejectedBonf=rejected_bonf,
        RejectedSidak=rejected_sidak,
        TestResults=pvalues,
        nComparisons=comparisons,
        bonferroniThreshold=bonferroni,
        sidakThreshold=sidak,
        table=table.copy(),
    )


def _missing(value):
    if value is None:
        return True
    try:
        return bool(np.isnan(value))
    except (TypeError, ValueError):
        return False
