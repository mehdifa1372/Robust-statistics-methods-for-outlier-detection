"""Measure association between two ordered categorical variables."""
import numpy as np
from scipy.stats import norm
from ._common import Result


def _standard_error(variance):
    return float(np.sqrt(max(float(variance), 0.0))) if np.isfinite(variance) else np.nan


def corrOrdinal(N, *, datamatrix=False, NoStandardErrors=False, conflev=.95):
    """Compute Goodman–Kruskal gamma, Kendall tau, and Somers' D.

    ``N`` is a contingency table unless ``datamatrix`` is true, in which case
    it must contain the two ordered categorical variables as columns.
    Returns coefficient and inferential summaries without plots or tables.
    """
    values = np.asarray(N)
    if datamatrix:
        if values.ndim != 2 or values.shape[1] != 2:
            raise ValueError("datamatrix input must have exactly two columns")
        keep = np.array([not any(x is None or (isinstance(x, (float, np.floating)) and np.isnan(x))
                                 for x in row) for row in values])
        records = values[keep]
        if records.shape[0] == 0:
            raise ValueError("datamatrix must contain at least one complete row")
        _, ri = np.unique(records[:, 0], return_inverse=True)
        _, ci = np.unique(records[:, 1], return_inverse=True)
        table = np.zeros((ri.max() + 1, ci.max() + 1), dtype=float)
        np.add.at(table, (ri, ci), 1)
    else:
        table = np.asarray(N, dtype=float)
        if table.ndim != 2 or not table.size or not np.isfinite(table).all() or np.any(table < 0):
            raise ValueError("N must be a nonempty table of finite nonnegative frequencies")
    if not np.isfinite(conflev) or not 0 < float(conflev) < 1:
        raise ValueError("conflev must be strictly between 0 and 1")
    table = table[np.ix_(table.sum(axis=1) > 0, table.sum(axis=0) > 0)]
    I, J = table.shape
    if min(I, J) < 2:
        raise ValueError("N must have at least two nonempty row and column categories")
    n = float(table.sum())
    if n < 2:
        raise ValueError("N must represent at least two observations")
    concordant = np.zeros_like(table)
    discordant = np.zeros_like(table)
    for i in range(I):
        for j in range(J):
            concordant[i, j] = table[i + 1:, j + 1:].sum() + table[:i, :j].sum()
            discordant[i, j] = table[i + 1:, :j].sum() + table[:i, j + 1:].sum()
    ncon_cells = table * concordant / 2
    ndis_cells = table * discordant / 2
    C, D = float(ncon_cells.sum()), float(ndis_cells.sum())
    difference = C - D
    total_pairs = n * (n - 1) / 2
    row_sums, col_sums = table.sum(axis=1), table.sum(axis=0)
    row_ties = float(np.sum(row_sums * (row_sums - 1) / 2))
    col_ties = float(np.sum(col_sums * (col_sums - 1) / 2))
    gamma = difference / (C + D) if C + D else np.nan
    tau_a = difference / total_pairs
    den_tau_b = np.sqrt(max(total_pairs - row_ties, 0) * max(total_pairs - col_ties, 0))
    tau_b = difference / den_tau_b if den_tau_b else np.nan
    m = min(I, J)
    tau_c = 2 * m * difference / (n**2 * (m - 1))
    wr, wc = n**2 - np.sum(row_sums**2), n**2 - np.sum(col_sums**2)
    somers = 2 * difference / wr if wr else np.nan
    coeffs = np.array([gamma, tau_a, tau_b, tau_c, somers], dtype=float)

    if NoStandardErrors:
        se_h0 = np.full(5, np.nan)
        se_h1 = np.full(5, np.nan)
        zscore = np.full(5, np.nan)
        pvalue = np.full(5, np.nan)
    else:
        d = concordant - discordant
        sum_d2 = float(np.sum(table * d**2))
        var_gamma = (4 / (C + D)**4) * np.sum(table * (D * concordant - C * discordant)**2) if C + D else np.nan
        se_gamma = _standard_error(var_gamma)
        se_gamma_h0 = _standard_error((sum_d2 - 4 * difference**2 / n) / (C + D)**2) if C + D else np.nan
        ci = d[table != 0]
        cbar = float(ci.sum() / n)
        var_tau_a = 2 / (n * (n - 1)) * (
            2 * (n - 2) / (n * (n - 1)**2) * np.sum((ci - cbar)**2) + 1 - tau_a**2)
        se_tau_a = _standard_error(var_tau_a)
        se_tau_a_h0 = _standard_error(2 * (2 * n + 5) / (9 * n * (n - 1)))
        Pi = table / n
        delta1 = np.sqrt(max(1 - np.sum((row_sums / n)**2), 0))
        delta2 = np.sqrt(max(1 - np.sum((col_sums / n)**2), 0))
        if delta1 and delta2:
            pdiff = d / n
            big_pdiff = 2 * difference / n**2
            tau_ij = ((2 * pdiff + big_pdiff * (col_sums / n)[None, :]) * delta2 * delta1
                      + (big_pdiff * (row_sums / n)[:, None] * delta2) / delta1)
            var_tau_b = (np.sum(Pi * tau_ij**2) - np.sum(Pi * tau_ij)**2) / ((delta1 * delta2)**4 * n)
            se_tau_b = _standard_error(var_tau_b)
        else:
            se_tau_b = np.nan
        se_tau_b_h0 = _standard_error(4 * (sum_d2 - 4 * difference**2 / n) / (wr * wc)) if wr and wc else np.nan
        var_tau_c = 4 * m**2 / ((m - 1)**2 * n**4) * (sum_d2 - 4 * difference**2 / n)
        se_tau_c = se_tau_c_h0 = _standard_error(var_tau_c)
        row_repeat = np.repeat(row_sums[:, None], J, axis=1)
        var_somers = 4 / wr**4 * np.sum(table * (wr * d - 2 * difference * (n - row_repeat))**2) if wr else np.nan
        se_somers = _standard_error(var_somers)
        se_somers_h0 = _standard_error(4 / wr**2 * (sum_d2 - 4 * difference**2 / n)) if wr else np.nan
        se_h0 = np.array([se_gamma_h0, se_tau_a_h0, se_tau_b_h0, se_tau_c_h0, se_somers_h0])
        se_h1 = np.array([se_gamma, se_tau_a, se_tau_b, se_tau_c, se_somers])
        zscore = np.divide(coeffs, se_h0, out=np.full(5, np.nan), where=np.isfinite(se_h0) & (se_h0 > 0))
        pvalue = 2 * norm.sf(np.abs(zscore))

    zcrit = norm.ppf((1 + float(conflev)) / 2)
    limits = np.column_stack((coeffs, se_h1, coeffs - zcrit * se_h1, coeffs + zcrit * se_h1))
    limits[:, 2:] = np.clip(limits[:, 2:], -1, 1)
    names = ("gamma", "taua", "taub", "tauc", "dyx")
    tests = np.column_stack((coeffs, se_h0, zscore, pvalue))
    return Result(N=table, gam=tests[0], taua=tests[1], taub=tests[2], tauc=tests[3],
                  som=tests[4], TestInd=tests, ConfLim=limits,
                  Contrib2CminusD=ncon_cells - ndis_cells, names=names)
