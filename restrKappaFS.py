"""Restrict von Mises–Fisher concentrations under a ratio constraint."""
import numpy as np
from scipy.optimize import minimize_scalar

from .vMFlogC import vMFlogC


def restrKappaFS(kappaHat, r, niini, p, restrfactor, tol=1e-8):
    """Maximize the weighted vMF likelihood subject to a concentration ratio.

    ``kappaHat``, ``r`` and ``niini`` contain one value per group. Empty
    groups (zero size or NaN concentration) do not affect the restriction and
    receive the mean restricted concentration in the result.
    """
    estimate = np.asarray(kappaHat, dtype=float)
    shape = estimate.shape
    if estimate.ndim > 1 and min(estimate.shape) > 1:
        raise ValueError("kappaHat must be a vector")
    estimate = estimate.reshape(-1)
    resultant = np.asarray(r, dtype=float).reshape(-1)
    sizes = np.asarray(niini, dtype=float).reshape(-1)
    if resultant.shape != estimate.shape or sizes.shape != estimate.shape:
        raise ValueError("kappaHat, r and niini must have the same number of elements")
    if np.isinf(estimate).any() or np.any(estimate[~np.isnan(estimate)] < 0):
        raise ValueError("kappaHat must be nonnegative or NaN for empty groups")
    if not np.isfinite(sizes).all() or np.any(sizes < 0):
        raise ValueError("niini must contain finite nonnegative group sizes")
    active = np.isfinite(estimate) & (sizes > 0)
    if np.any((resultant[active] < 0) | (resultant[active] > 1) |
              ~np.isfinite(resultant[active])):
        raise ValueError("r must be finite and in [0, 1] for nonempty groups")
    if isinstance(p, (bool, np.bool_)) or not np.isscalar(p) or int(p) != p or p < 2:
        raise ValueError("p must be an integer >= 2")
    restrfactor = float(restrfactor)
    tol = float(tol)
    if np.isnan(restrfactor) or restrfactor < 1:
        raise ValueError("restrfactor must be >= 1")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")

    if not np.any(active):
        return np.full(shape if shape else (), np.nan)
    values, means, weights = estimate[active], resultant[active], sizes[active]
    restricted = values.copy()
    if values.size > 1 and np.any(values > 0) and np.isfinite(restrfactor):
        positive = values[values > 0]
        already_satisfies = positive.size == values.size and positive.max() / positive.min() <= restrfactor
        if not already_satisfies:
            max_value = float(values.max())
            if max_value > 0:
                low = np.log(max_value) - 40.0 if np.any(values == 0) else np.log(values.min() / restrfactor)
                high = np.log(max_value)
                normalized_weights = weights / weights.sum()

                def loss(log_floor):
                    floor = np.exp(log_floor)
                    candidate = np.clip(values, floor, restrfactor * floor)
                    return float(np.sum(normalized_weights *
                                        (-vMFlogC(candidate, int(p)) - candidate * means)))

                optimum = minimize_scalar(loss, bounds=(low, high), method="bounded",
                                          options={"xatol": tol})
                if not optimum.success:
                    raise RuntimeError("Concentration restriction optimization did not converge")
                floor = np.exp(optimum.x)
                restricted = np.clip(values, floor, restrfactor * floor)
    result = np.full(estimate.size, np.nan)
    result[active] = restricted
    empty = ~active
    if np.any(empty):
        result[empty] = float(np.mean(restricted))
    return result.reshape(shape) if shape else float(result[0])
