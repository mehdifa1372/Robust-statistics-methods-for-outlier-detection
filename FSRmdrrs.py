"""Collect minimum-deletion-residual paths from random regression starts."""
import numpy as np

from ._common import Result, integer
from ._input_checks import _design
from ._search_paths import regression_path


def FSRmdrrs(y, X, *, init=None, intercept=True, bsbsteps=None, nsimul=200,
             random_state=None, max_attempts=100):
    """Aggregate minimum-deletion-residual paths from random regression starts.

    ``mdrrs`` contains the subset size and one residual path per start.
    ``BBrs`` stores the subset membership paths at the requested sizes.
    Nonfinite rows are omitted, with ``units`` mapping retained rows to input.
    """
    response = np.asarray(y, dtype=float)
    if response.ndim == 2 and 1 in response.shape:
        response = response.reshape(-1)
    if response.ndim != 1:
        raise ValueError("y must be a vector")
    predictors = np.asarray(X, dtype=float)
    if predictors.ndim == 1:
        predictors = predictors[:, None]
    if predictors.ndim != 2 or predictors.shape[0] != response.size or predictors.shape[1] == 0:
        raise ValueError("X must have one row per response value")
    if not isinstance(intercept, (bool, np.bool_)):
        raise ValueError("intercept must be boolean")
    units = np.flatnonzero(np.isfinite(response) & np.isfinite(predictors).all(axis=1))
    response, predictors = response[units], predictors[units]
    _, design, n, p = _design(response, predictors, intercept, check_rank=True,
                               remove_duplicate_constants=False)
    if n <= p + 1:
        raise ValueError("Need more complete observations than p + 1")
    nsimul = integer(nsimul, "nsimul")
    max_attempts = integer(max_attempts, "max_attempts")
    default_init = p + 1 if n <= 40 else min(3 * p + 1, (n + p + 1) // 2)
    init = default_init if init is None else integer(init, "init")
    if init < p + 1 or init >= n:
        raise ValueError("init must be between p + 1 and n - 1")

    if bsbsteps is None or (np.isscalar(bsbsteps) and bsbsteps == 0):
        if n <= 500:
            saved_steps = np.arange(init, n + 1, dtype=int)
        else:
            saved_steps = np.unique(np.r_[init, np.arange(100, n + 1, 100)]).astype(int)
            saved_steps = saved_steps[saved_steps >= init]
    else:
        raw_steps = np.asarray(bsbsteps)
        if raw_steps.ndim == 0:
            raw_steps = raw_steps.reshape(1)
        if raw_steps.ndim != 1 or not np.issubdtype(raw_steps.dtype, np.number):
            raise ValueError("bsbsteps must be zero or a vector of subset sizes")
        if not np.isfinite(raw_steps).all() or np.any(raw_steps != np.floor(raw_steps)):
            raise ValueError("bsbsteps must contain integer subset sizes")
        saved_steps = np.unique(raw_steps.astype(int))
        if np.any(saved_steps < init) or np.any(saved_steps > n):
            raise ValueError("bsbsteps values must be between init and n")

    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    mdrrs = np.column_stack((np.arange(init, n, dtype=int),
                             np.full((n - init, nsimul), np.nan)))
    BBrs = np.full((n, len(saved_steps), nsimul), np.nan)
    failed_starts = 0
    for run in range(nsimul):
        path = None
        for _ in range(max_attempts):
            subset = np.sort(rng.choice(n, p, replace=False))
            if np.linalg.matrix_rank(design[subset]) < p:
                failed_starts += 1
                continue
            try:
                candidate = regression_path(response, predictors, subset,
                                            intercept=intercept, init=init)
            except (ValueError, np.linalg.LinAlgError):
                failed_starts += 1
                continue
            if candidate.mdr.shape[0] != n - init:
                failed_starts += 1
                continue
            path = candidate
            break
        if path is None:
            raise RuntimeError(f"Could not find a valid full-rank random start for run {run + 1}")
        mdrrs[:, run + 1] = path.mdr[:, 1]
        step_positions = {int(m): j for j, m in enumerate(path.steps)}
        for col, m in enumerate(saved_steps):
            BBrs[:, col, run] = path.BB[:, step_positions[int(m)]]

    return Result(method="FSRmdrrs", mdrrs=mdrrs, BBrs=BBrs,
                  bsbsteps=saved_steps, init=init, nsimul=nsimul,
                  internationaltrade=False, y=response.copy(), X=predictors.copy(),
                  units=units, failed_starts=failed_starts)
