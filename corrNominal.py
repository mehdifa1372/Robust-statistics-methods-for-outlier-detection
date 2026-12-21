"""Measure association between two unordered categorical variables."""
import numpy as np
from scipy.stats import chi2
from ._common import Result


def corrNominal(N, *, datamatrix=False):
    """Return chi-square, Cramer's V, and directional association measures.

    ``N`` is a contingency table by default. With ``datamatrix=True``, its
    two columns are treated as the categorical variables and a table is
    constructed. The result includes chi-square inference and descriptive
    association coefficients.
    """
    values = np.asarray(N)
    if datamatrix:
        if values.ndim != 2 or values.shape[1] != 2:
            raise ValueError("datamatrix input must have exactly two columns")
        def missing(value):
            if value is None:
                return True
            try:
                return bool(np.isnan(value))
            except (TypeError, ValueError):
                return False
        records = values[np.array([not any(missing(v) for v in row) for row in values])]
        if records.shape[0] == 0:
            raise ValueError("datamatrix must contain at least one complete row")
        _, row_ids = np.unique(records[:, 0], return_inverse=True)
        _, col_ids = np.unique(records[:, 1], return_inverse=True)
        table = np.zeros((row_ids.max() + 1, col_ids.max() + 1), dtype=float)
        np.add.at(table, (row_ids, col_ids), 1)
    else:
        table = np.asarray(N, dtype=float)
        if table.ndim != 2 or not table.size or not np.isfinite(table).all() or np.any(table < 0):
            raise ValueError("N must be a nonempty table of finite nonnegative frequencies")
    total = float(table.sum())
    if total <= 0:
        raise ValueError("N must have a positive total frequency")
    rows, cols = table.sum(axis=1), table.sum(axis=0)
    table = table[np.ix_(rows > 0, cols > 0)]
    rows, cols = table.sum(axis=1), table.sum(axis=0)
    nr, nc = table.shape
    if min(nr, nc) < 2:
        raise ValueError("N must have at least two nonempty row and column categories")
    total = float(table.sum())
    expected = rows[:, None] * cols[None, :] / total
    chi_square = float(np.sum((table - expected)**2 / expected))
    df = (nr - 1) * (nc - 1)
    phi = float(np.sqrt(chi_square / total))
    cramer_v = float(phi / np.sqrt(min(nr - 1, nc - 1)))
    column_max = float(np.max(cols))
    lambda_yx = (float(np.max(table, axis=1).sum()) - column_max) / (total - column_max) if total > column_max else np.nan
    denominator_tau = total**2 - float(np.sum(cols**2))
    tau_yx = (total * float(np.sum(table**2 / rows[:, None])) - float(np.sum(cols**2))) / denominator_tau if denominator_tau else np.nan
    positive = table > 0
    entropy_y = -float(np.sum((cols / total) * np.log(cols / total)))
    mutual_information = float(np.sum((table[positive] / total) * np.log(table[positive] / expected[positive])))
    hyx = mutual_information / entropy_y if entropy_y else np.nan
    result = Result(N=table, Chi2=chi_square, Chi2pval=float(chi2.sf(chi_square, df)),
                    Phi=phi, CramerV=cramer_v, GKlambdayx=float(lambda_yx),
                    tauyx=float(tau_yx), Hyx=float(hyx))
    if table.shape == (2, 2):
        numerator = table[0, 0] * table[1, 1]
        denominator = table[0, 1] * table[1, 0]
        theta = float(numerator / denominator) if denominator else (np.inf if numerator else np.nan)
        result.theta = theta
        if np.isnan(theta):
            result.Q = result.U = np.nan
        else:
            result.Q = float((theta - 1) / (theta + 1)) if np.isfinite(theta) else 1.0
            result.U = float((np.sqrt(theta) - 1) / (np.sqrt(theta) + 1)) if np.isfinite(theta) else 1.0
    return result
