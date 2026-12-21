"""Align cluster labels across several clustering results."""
import numpy as np


def ClusterRelabel(IDX, pivotunits):
    """Relabel assignment vectors so selected zero-based units have stable labels.

    IDX is a rectangular sequence of assignment vectors. Label zero marks an
    unassigned unit and is preserved. Returns relabeled vectors and the label
    swaps applied to the first result.
    """
    rows = [list(row) for row in IDX]
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("IDX must be a nonempty rectangular collection of assignment vectors")
    pivots = np.asarray(pivotunits)
    if pivots.ndim != 1 or not np.issubdtype(pivots.dtype, np.integer) or np.any(pivots < 0):
        raise ValueError("pivotunits must be a vector of zero-based unit indices")
    arrays = [[np.asarray(item).copy() for item in row] for row in rows]
    first = arrays[0][0]
    if first.ndim != 1 or (pivots.size and np.max(pivots) >= first.size):
        raise ValueError("Each assignment vector must cover every pivot unit")
    mapping = []
    for i, row in enumerate(arrays):
        for j, labels in enumerate(row):
            if labels.ndim != 1:
                raise ValueError("Each cluster assignment must be one-dimensional")
            active = np.unique(labels[labels != 0])
            for target, old in enumerate(active, start=1):
                labels[labels == old] = target
            limit = min(len(pivots), max(len(active) - 1, 0))
            for target_index in range(limit):
                target = target_index + 1
                old = labels[pivots[target_index]]
                if old > target:
                    original = labels.copy()
                    labels[original == old] = target
                    labels[original == target] = old
                    if i == 0 and j == 0:
                        mapping.append((int(old), target))
    result = [[labels for labels in row] for row in arrays]
    return result, np.asarray(mapping, dtype=int).reshape(-1, 2)
