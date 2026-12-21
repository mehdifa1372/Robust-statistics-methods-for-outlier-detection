"""Run regression Forward Search with automatic outlier detection."""

import numpy as np

from .FSRcore import FSRcore
from .LXS import LXS
from ._common import (regression_data, probability, least_squares,
                      regression_result)
from ._forward import starting_subset, monitor_start


def FSR(y, X, *, intercept=True, nsamp=500, random_state=None,
        initial_subset=None, init=None, conflev=0.975, bonflev=None):
    """Run the forward regression search and detect outliers from its path.

    A robust LXS subset starts the search unless ``initial_subset`` is
    supplied. The returned outlier set follows the envelope signal rules in
    :func:`FSRcore`. ``bonflev`` selects a Bonferroni threshold; when omitted,
    the standard sequential envelope rules are used.
    """
    y, X = regression_data(y, X, intercept)
    n, p = X.shape
    conflev = probability(conflev, "conflev")
    if n < p + 3:
        raise ValueError("Forward regression search requires n >= p+3")
    if initial_subset is None:
        initial = LXS(y, X, intercept=False, lms=2, nsamp=nsamp,
                      random_state=random_state)
        subset = np.sort(initial.subset)
    else:
        subset = starting_subset(initial_subset, n, p)
    init = monitor_start(init, n, p, len(subset))

    monitoring = []
    betas = []
    variances = []
    subsets = []
    for m in range(len(subset), n + 1):
        beta_hat = least_squares(X[subset], y[subset])
        residuals = y - X @ beta_hat
        variance = float(np.sum(residuals[subset] ** 2) / (m - p))
        subsets.append(subset.copy())
        betas.append(beta_hat.copy())
        variances.append(variance)
        if m == n:
            break

        outside = np.setdiff1d(np.arange(n), subset)
        _, R = np.linalg.qr(X[subset], mode="reduced")
        Z = np.linalg.solve(R.T, X[outside].T)
        leverage = np.sum(Z * Z, axis=0)
        scale = np.sqrt(variance)
        eps = 100 * np.finfo(float).eps * max(np.max(np.abs(y)), np.finfo(float).tiny)
        if scale <= eps:
            minimum = 0.0 if np.min(np.abs(residuals[outside])) <= eps else np.inf
        else:
            minimum = float(np.min(np.abs(residuals[outside]) /
                                   (scale * np.sqrt(1 + leverage))))
        monitoring.append((m, minimum))
        subset = np.sort(np.argsort(residuals ** 2, kind="stable")[:m + 1])

    start_size = len(subsets[0])
    path_by_size = {len(current): current for current in subsets}
    step_sizes = np.arange(init, n + 1, dtype=int)
    if any(int(m) not in path_by_size for m in step_sizes):
        raise RuntimeError("Forward Search path does not cover all requested steps")
    first = init - start_size
    Bcoeff = np.column_stack((step_sizes, np.asarray(betas[first:])))
    S2 = np.column_stack((step_sizes, np.asarray(variances[first:])))
    BB = np.full((n, step_sizes.size), np.nan)
    for j, m in enumerate(step_sizes):
        members = path_by_size[int(m)]
        BB[members, j] = members

    Un = np.full((max(0, n - init), 11), np.nan)
    if init < n:
        for row, m in enumerate(range(init + 1, n + 1)):
            added = np.setdiff1d(path_by_size[m], path_by_size[m - 1])
            Un[row, 0] = m
            Un[row, 1:1 + min(10, added.size)] = added[:10]

    INP = {
        "y": y, "X": X, "n": n, "p": p,
        "mdr": np.asarray(monitoring, dtype=float), "init": init,
        "Un": Un, "bb": BB, "Bcoeff": Bcoeff, "S2": S2,
    }
    core = FSRcore(INP, options={"bonflev": bonflev})
    if np.isscalar(core.outliers) and np.isnan(core.outliers):
        detected = np.array([], dtype=int)
        selected = np.arange(n)
    else:
        detected = np.asarray(core.outliers, dtype=int).reshape(-1)
        selected = np.setdiff1d(np.arange(n), detected)

    out = regression_result("FSR", X, y, np.asarray(core.beta), core.scale,
                            np.isin(np.arange(n), selected), conflev,
                            signal_step=core.signal_step,
                            detection_rule="FSRcore",
                            monitoring=np.asarray(monitoring, dtype=float),
                            beta_path=np.asarray(betas),
                            scale_path=np.sqrt(np.asarray(variances)),
                            subset_path=subsets)
    out["residual_outliers"] = out.outliers.copy()
    out["outliers"] = detected
    out["ListOut"] = detected if detected.size else np.nan
    out["n_outliers"] = int(detected.size)
    out["nout"] = core.nout
    out["Un"] = core.Un
    return out
