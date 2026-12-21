"""Select an order statistic without sorting the full input."""
import numpy as np


def quickselectFS(A, k, kiniindex=None, *, return_partition=False):
    """Return the element at zero-based rank ``k`` in ``A``.

    ``kiniindex`` is an optional zero-based pivot hint. With
    ``return_partition=True``, also return a copy whose first ``k`` entries
    are sorted and whose element at ``k`` is the selected value.
    """
    values = np.asarray(A)
    if (values.ndim != 1 or values.size == 0 or np.iscomplexobj(values)
            or not np.issubdtype(values.dtype, np.number)
            or not np.all(np.isfinite(values))):
        raise ValueError("A must be a nonempty real vector")
    if isinstance(k, (bool, np.bool_)) or not np.isscalar(k) or not np.isfinite(k) or int(k) != k:
        raise ValueError("k must be an integer")
    k = int(k)
    if k < 0 or k >= values.size:
        raise ValueError("k must be a zero-based index into A")
    if kiniindex is not None:
        if isinstance(kiniindex, (bool, np.bool_)) or not np.isscalar(kiniindex) or int(kiniindex) != kiniindex or not 0 <= kiniindex < values.size:
            raise ValueError("kiniindex must be a zero-based index into A")
    partition = values.copy()
    if kiniindex is not None:
        partition[k], partition[int(kiniindex)] = partition[int(kiniindex)], partition[k]
    partition.partition(k)
    selected = partition[k].item() if hasattr(partition[k], "item") else partition[k]
    if return_partition:
        partition[:k].sort()
        return selected, partition
    return selected
