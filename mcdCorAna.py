"""Robust minimum covariance determinant analysis of contingency profiles."""

import numpy as np
from scipy.stats import chi2

from ._common import RawReweighted, Result, probability
from .mahalCorAna import mahalCorAna
from .mcd import mcd


def mcdCorAna(N, *, bdp=None, h=None, nsamp=500, conflev=0.975,
              random_state=None, max_iter=100, tol=1e-7, bestr=5,
              smallsamplecor=True):
    """Estimate robust centers and distances for contingency-table row profiles.

    The input is a nonnegative contingency table. MCD subset selection is
    performed on row profiles after dropping the final compositional
    coordinate; reported distances use the correspondence-analysis diagonal
    metric and the fitted profile center.

    Returns ``(raw, reweighted)`` results, each containing squared robust
    distances and zero-based outlier indices.
    """
    table = np.asarray(N, dtype=float)
    if table.ndim != 2 or min(table.shape, default=0) < 2:
        raise ValueError("N must be a two-dimensional contingency table with at least two rows and columns")
    if not np.isfinite(table).all() or np.any(table < 0):
        raise ValueError("N must contain finite nonnegative counts")
    row_totals = table.sum(axis=1)
    active_rows = row_totals > 0
    active_columns = table.sum(axis=0) > 0
    table = table[np.ix_(active_rows, active_columns)]
    row_totals = table.sum(axis=1)
    if table.shape[0] <= 2 or table.shape[1] <= 1:
        raise ValueError("The table must have at least three nonempty rows and two nonempty columns")
    profiles = table / row_totals[:, None]
    n, columns = profiles.shape
    reduced = profiles[:, :-1]

    conflev = probability(conflev, "conflev")
    if bdp is not None and float(bdp) == 0:
        if h is not None:
            raise ValueError("Supply h or bdp, not both")
        h, bdp = n, None

    fit = mcd(reduced, bdp=bdp, h=h, nsamp=nsamp, conflev=conflev,
              random_state=random_state, max_iter=max_iter, tol=tol,
              bestr=bestr, smallsamplecor=smallsamplecor)
    core_raw, core_reweighted = fit.raw, fit.reweighted
    cutoff = chi2.ppf(conflev, columns - 1)

    def full_center(center):
        first = np.asarray(center, dtype=float).reshape(-1)
        return np.r_[first, 1.0 - first.sum()]

    raw_loc = full_center(core_raw.loc)
    if np.any(raw_loc <= 0):
        raise ValueError("MCD subset produced a nonpositive row-profile center")
    raw_md = mahalCorAna(profiles, raw_loc)
    raw_cov = np.diag(raw_loc)
    effective_bdp = 0.0 if core_raw.h == n else (n - core_raw.h + 1) / n
    raw = Result(method="mcdCorAna", h=core_raw.h, bdp=effective_bdp,
                 loc=raw_loc, cov=raw_cov, obj=float(np.prod(raw_loc)),
                 bsb=np.flatnonzero(core_raw.weights > 0), md=raw_md,
                 outliers=np.flatnonzero(raw_md > cutoff), conflev=conflev,
                 N=table.copy(), Y=profiles.copy(), active_rows=np.flatnonzero(active_rows),
                 active_columns=np.flatnonzero(active_columns), cutoff=float(cutoff),
                 class_name="mcdCorAna")
    raw["class"] = "mcdCorAna"

    weights = np.asarray(core_reweighted.weights, dtype=float)
    positive = weights > 0
    if not np.any(positive):
        raise ValueError("MCD reweighting retained no row profiles")
    rew_loc = np.average(profiles, axis=0, weights=weights)
    if np.any(rew_loc <= 0):
        raise ValueError("Reweighted profile center contains a nonpositive coordinate")
    rew_md = mahalCorAna(profiles, rew_loc)
    reweighted = Result(method="mcdCorAna", N=table.copy(), Y=profiles.copy(),
                        loc=rew_loc, cov=np.diag(rew_loc), md=rew_md,
                        h=int(positive.sum()), weights=weights,
                        outliers=np.flatnonzero(rew_md > cutoff),
                        EmpEnv=float(cutoff), conflev=conflev,
                        active_rows=np.flatnonzero(active_rows),
                        active_columns=np.flatnonzero(active_columns),
                        class_name="mcdCorAna")
    reweighted["class"] = "mcdCorAna"
    return RawReweighted(raw, reweighted)
