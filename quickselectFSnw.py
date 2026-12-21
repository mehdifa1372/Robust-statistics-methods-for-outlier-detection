"""Select a weighted order statistic when weights may be negative."""
import numpy as np
from .quickselectFSw import quickselectFSw


def quickselectFSnw(D, W, p=0.5, *, return_partition=False):
    """Return a weighted order statistic using absolute weights and signed values."""
    values, weights = np.asarray(D, dtype=float), np.asarray(W, dtype=float)
    if values.ndim != 1 or weights.shape != values.shape or values.size == 0:
        raise ValueError("D and W must be nonempty vectors of equal length")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(weights)) or not np.any(weights):
        raise ValueError("D and W must be finite, with at least one nonzero weight")
    transformed = np.sign(weights) * values
    if return_partition:
        _, _, index, partition = quickselectFSw(transformed, np.abs(weights), p, return_partition=True)
        return values[index], weights[index], index, partition
    _, _, index = quickselectFSw(transformed, np.abs(weights), p)
    return values[index], weights[index], index
