"""Monitor deletion t statistics for predictors in a robust forward search."""
import numpy as np
from ._common import Result, integer
from .LXS import LXS


def FSRaddt(y, X, *, DataVars=None, h=None, nsamp=None, init=None,
            intercept=True, random_state=None, max_iter=50, tol=1e-8,
            plots=0, **kwargs):
    """Run one forward search per selected predictor and monitor its added t test.

    Returns a :class:`Result` with ``Tdel``, ``S2del``, ``Un``, ``bs``, ``y``,
    ``X``, ``la`` and ``class`` fields. Row indices in ``bs`` and ``Un`` are
    zero-based. The monitored predictors can be selected through ``DataVars``.
    """
    if kwargs:
        raise TypeError(f"Unsupported options: {', '.join(sorted(kwargs))}")
    if plots not in (0, False, None):
        raise NotImplementedError("FSRaddt is numerical; plotting is not supported")
    response = np.asarray(y, dtype=float).reshape(-1)
    design0 = np.asarray(X, dtype=float)
    if design0.ndim == 1:
        design0 = design0[:, None]
    if design0.ndim != 2 or design0.shape[0] != response.size:
        raise ValueError("X must have one row per response")
    if intercept:
        design = np.column_stack((np.ones(response.size), design0))
    else:
        design = design0.copy()
    valid = np.isfinite(response) & np.isfinite(design).all(axis=1)
    original_rows = np.flatnonzero(valid)
    response, design = response[valid], design[valid]
    n, p = design.shape
    if n <= p + 1 or np.linalg.matrix_rank(design) < p:
        raise ValueError("The complete-case design must have full rank and n > p + 1")
    constant = [j for j in range(p) if np.ptp(design[:, j]) <= np.finfo(float).eps]
    if intercept and constant and constant[0] == 0:
        tested = [j for j in range(p) if j != 0]
    else:
        tested = list(range(p))
    if DataVars is not None:
        raw = np.asarray(DataVars)
        if raw.ndim > 1 or (raw.size and (not np.issubdtype(raw.dtype, np.number)
                                          or not np.isfinite(raw.astype(float)).all()
                                          or np.any(raw.astype(float) != np.floor(raw.astype(float))))):
            raise ValueError("DataVars must contain integer predictor indices")
        selected = raw.astype(int).reshape(-1)
        if np.any(selected < 0) or np.any(selected >= len(tested)):
            raise ValueError("DataVars indices must address the non-intercept columns, starting at zero")
        tested = [tested[k] for k in selected]
    if not tested:
        raise ValueError("At least one predictor must be selected")
    p1 = p - 1 if intercept else p
    h = int(np.floor(.5 * (n + p + 1))) if h is None else integer(h, "h", p)
    if h >= n:
        raise ValueError("h must be smaller than the number of complete observations")
    if nsamp is None:
        nsamp = min(1000, __import__("math").comb(n, p1))
    init = (p + 1 if n < 40 else min(3 * p + 1, int(np.floor(.5 * (n + p + 1))))) if init is None else integer(init, "init", p)
    if init > n:
        raise ValueError("init cannot exceed the number of complete observations")

    steps = np.arange(init, n + 1)
    tdel = np.column_stack((steps, np.zeros((steps.size, len(tested)))))
    s2del = tdel.copy()
    searches, initial = [], []
    for col_idx in tested:
        reduced = np.delete(design, col_idx, axis=1)
        added = design[:, col_idx]
        predictors = reduced[:, 1:] if intercept else reduced
        fit = LXS(response, predictors,
                  intercept=intercept, h=h, nsamp=nsamp, random_state=random_state,
                  max_iter=max_iter, tol=tol)
        subset = np.asarray(fit.bs, dtype=int).reshape(-1)
        subset = np.unique(subset)
        if subset.size < reduced.shape[1] or np.any(subset >= n):
            raise ValueError("LXS returned an invalid initial subset")
        initial_subset_at_p = None
        entered = np.full((max(n-init, 0), 11), np.nan)
        if entered.shape[0]:
            entered[:, 0] = np.arange(init + 1, n + 1)
        for m in range(subset.size, n + 1):
            if m == p:
                initial_subset_at_p = original_rows[subset].copy()
            xb = reduced[subset]
            yb = response[subset]
            augmented = np.column_stack((xb, added[subset]))
            beta, _, rank, _ = np.linalg.lstsq(augmented, yb, rcond=None)
            if rank < augmented.shape[1] or m <= augmented.shape[1]:
                stat = variance = np.nan
            else:
                residual = yb - augmented @ beta
                variance = float(residual @ residual / (m - augmented.shape[1]))
                cov = np.linalg.pinv(augmented.T @ augmented)
                denom = variance * cov[-1, -1]
                stat = float(beta[-1] / np.sqrt(denom)) if denom > 0 else np.nan
            if m >= init:
                tdel[m-init, len(initial)+1] = stat
                s2del[m-init, len(initial)+1] = variance
            if m == n:
                break
            reduced_beta, _, reduced_rank, _ = np.linalg.lstsq(xb, yb, rcond=None)
            if reduced_rank < reduced.shape[1]:
                raise ValueError("A forward subset became rank deficient")
            residual_all = response - reduced @ reduced_beta
            new_subset = np.argsort(residual_all**2, kind="stable")[:m+1]
            difference = np.setdiff1d(new_subset, subset, assume_unique=False)
            if difference.size and m >= init:
                outrow = m-init
                entered[outrow, 1:1+min(10, difference.size)] = original_rows[difference[:10]]
            subset = new_subset
        searches.append(entered)
        initial.append(initial_subset_at_p if initial_subset_at_p is not None
                       else original_rows[np.asarray(fit.bs, dtype=int)].copy())
    result = Result(Tdel=tdel, S2del=s2del, Un=searches,
                    bs=np.column_stack(initial), y=response, X=design,
                    la=np.asarray(tested, dtype=int))
    result["class"] = "FSRaddt"
    return result
