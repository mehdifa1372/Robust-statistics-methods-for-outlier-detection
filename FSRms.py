"""Summarize robust Cp model selection across several subset sizes."""
import numpy as np

from ._common import Result, integer
from .FSRcp import FSRcp


def FSRms(y, X, *, smallpint=None, intercept=True, h=None, nsamp=1000,
          lms=1, init=None, fin_step=None, first_k=3, ignore=1,
          ExclThresh=.99999, plots=0, random_state=None, max_iter=50,
          tol=1e-8, **kwargs):
    """Run robust Cp monitoring for a range of candidate model dimensions.

    Returns ``paths``, a mapping from coefficient count to the corresponding
    complete :func:`FSRcp` output, and ``stor``, a numeric summary of each
    candidate model. ``stor`` columns are maximum, minimum, mean and median
    Cp in the central search region, model dimension, predictor count, final
    Cp, and maximum Cp over the monitored path. Plotting options are omitted.
    ``ignore`` is accepted for compatibility; nested-model pruning is not
    applied, so every requested subset is evaluated.
    """
    if kwargs:
        raise TypeError(f"Unsupported options: {', '.join(sorted(kwargs))}")
    if plots not in (0, False, None):
        raise NotImplementedError("FSRms is numerical; candlestick plots are not supported")
    if ignore not in (0, 1, False, True):
        raise ValueError("ignore must be 0 or 1")
    design = np.asarray(X, dtype=float)
    if design.ndim == 1:
        design = design[:, None]
    if design.ndim != 2:
        raise ValueError("X must be a two-dimensional predictor matrix")
    q = design.shape[1]
    min_size = 2 if intercept else 1
    max_size = q if intercept else q - 1
    if smallpint is None:
        sizes = list(range(max_size, min_size - 1, -1))
    else:
        raw_sizes = np.asarray(smallpint, dtype=float).reshape(-1)
        if (raw_sizes.size == 0 or not np.isfinite(raw_sizes).all()
                or np.any(raw_sizes != np.floor(raw_sizes))):
            raise ValueError("smallpint must contain integer model dimensions")
        sizes = list(dict.fromkeys(raw_sizes.astype(int).tolist()))
        if any(size < min_size or size > (q + int(bool(intercept))) for size in sizes):
            raise ValueError("smallpint contains a model dimension outside the available range")
    if not sizes:
        raise ValueError("No candidate model sizes are available")
    if not np.isscalar(ExclThresh) or not 0 < ExclThresh < 1:
        raise ValueError("ExclThresh must lie strictly between zero and one")
    first_k = integer(first_k, "first_k")
    paths = {}
    summary = []
    models = []
    influential = []
    excluded_models = []
    response = np.asarray(y, dtype=float).reshape(-1)
    valid = np.isfinite(response) & np.isfinite(design).all(axis=1)
    n = int(valid.sum())
    full_p = q + int(bool(intercept))
    h_use = int(np.floor((n + full_p + 1) / 2)) if h is None else h
    init_use = (full_p + 1 if n < 40 else min(3 * full_p + 1,
                int(np.floor((n + full_p + 1) / 2)))) if init is None else init
    if fin_step is None:
        left_count, right_count = max(1, int(round(.2*n))), max(1, int(round(.05*n)))
    else:
        pair = np.asarray(fin_step, dtype=float).reshape(-1)
        if pair.size != 2 or not np.isfinite(pair).all() or np.any(pair <= 0):
            raise ValueError("fin_step must be a positive pair")
        if np.all(pair <= .5):
            left_count, right_count = np.maximum(1, np.round(n*pair).astype(int))
        else:
            if np.any(pair != np.floor(pair)):
                raise ValueError("fin_step must contain two fractions in (0,.5] or two integer counts")
            left_count, right_count = pair.astype(int)
    for size in sizes:
        n_predictors = size-int(bool(intercept))
        applicable_exclusions = [model for model in excluded_models
                                 if len(model) >= n_predictors]
        path = FSRcp(
            response, design, size, intercept=intercept, h=h_use, lms=lms,
            nsamp=nsamp, init=init_use, aic=False, fin_step=left_count, first_k=first_k,
            ExclThresh=ExclThresh,
            Excl=applicable_exclusions or None,
            random_state=random_state,
            max_iter=max_iter, tol=tol,
        )
        paths[size] = path
        if ignore and hasattr(path, "Ajout") and path.Ajout.size:
            excluded_models.extend(tuple(int(v) for v in row) for row in path.Ajout)
        if not hasattr(path, "MAL"):
            continue
        cp_path = np.asarray(path.MAL, dtype=float)
        start = max(0, cp_path.shape[0] - int(left_count))
        stop = max(start + 1, cp_path.shape[0] - int(right_count))
        for col, label in enumerate(path.LAB, start=1):
            cp_values = cp_path[:, col]
            central = cp_values[start:stop]
            central = central[np.isfinite(central)]
            finite = cp_values[np.isfinite(cp_values)]
            if not finite.size:
                continue
            if central.size:
                cmax, cmin, cmean, cmedian = (float(np.max(central)), float(np.min(central)),
                                              float(np.mean(central)), float(np.median(central)))
            else:
                cmax = cmin = cmean = cmedian = np.nan
            model_indices = tuple(int(v) for v in label.split(",") if v)
            models.append(model_indices)
            summary.append([cmax, cmin, cmean, cmedian, size,
                            size-int(bool(intercept)), float(cp_values[-1]), float(np.max(finite))])
            if central.size:
                transition = np.asarray(path.UnAll[col-1], dtype=float)
                for transition_row in transition:
                    entry_step = int(transition_row[0])
                    if entry_step <= n-int(right_count) or entry_step > n:
                        continue
                    path_index = entry_step - int(cp_path[0, 0])
                    if path_index < 0 or path_index >= cp_values.size:
                        continue
                    value = cp_values[path_index]
                    if not np.isfinite(value) or (cmin <= value <= cmax):
                        continue
                    for unit in transition_row[1:]:
                        if np.isfinite(unit):
                            influential.append([float(size), float(value),
                                                float(entry_step), float(unit)])
    stor = np.asarray(summary, dtype=float).reshape(-1, 8)
    full_dimension = q + int(bool(intercept))
    monitored = [path.MAL for path in paths.values() if hasattr(path, "MAL")]
    if monitored:
        mal = np.column_stack([monitored[0][:, 0]] +
                              [matrix[:, col] for matrix in monitored
                               for col in range(1, matrix.shape[1])])
        labels = [label for path in paths.values() if hasattr(path, "LAB")
                  for label in path.LAB]
    else:
        mal = np.empty((0, 0))
        labels = []
    return Result(paths=paths, stor=stor, MAL=mal, LAB=labels,
                  outl=np.asarray(influential, dtype=float).reshape(-1, 4),
                  siz=np.array([n, full_dimension]), models=models,
                  smallpint=np.asarray(sizes, dtype=int))
