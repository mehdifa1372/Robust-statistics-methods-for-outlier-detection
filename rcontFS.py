"""Generate random contingency tables with fixed marginal totals."""
import numpy as np

from ._common import Result


def rcontFS(I, J, nrowt, ncolt, *, algorithm="all", nocheck=False,
            random_state=None):
    """Generate a random ``I``-by-``J`` table with fixed margins.

    ``algorithm`` may be ``"144"`` (random permutation), ``"159"``
    (sequential conditional hypergeometric sampling), or ``"all"``. The
    returned :class:`Result` contains ``m144`` and/or ``m159`` fields.
    ``random_state`` accepts a seed or NumPy random generator.
    """
    if isinstance(I, (bool, np.bool_)) or not np.isscalar(I) or not np.isfinite(I) or int(I) != I or I < 2:
        raise ValueError("I must be an integer of at least 2")
    if isinstance(J, (bool, np.bool_)) or not np.isscalar(J) or not np.isfinite(J) or int(J) != J or J < 2:
        raise ValueError("J must be an integer of at least 2")
    I, J = int(I), int(J)
    rows = _margins(nrowt, I, "nrowt")
    columns = _margins(ncolt, J, "ncolt")
    if not isinstance(nocheck, (bool, np.bool_)):
        raise ValueError("nocheck must be boolean")
    if int(rows.sum()) != int(columns.sum()):
        raise ValueError("Row and column totals must have the same grand total")
    if algorithm not in {"all", "144", "159"}:
        raise ValueError("algorithm must be 'all', '144', or '159'")
    rng = (random_state if isinstance(random_state, np.random.Generator)
           else np.random.default_rng(random_state))
    output = Result()
    if algorithm in {"all", "144"}:
        output.m144 = _boyett(rows, columns, rng)
    if algorithm in {"all", "159"}:
        output.m159 = _patefield(rows, columns, rng)
    return output


def _margins(values, length, name):
    try:
        raw = np.asarray(values, dtype=float).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain integer counts") from exc
    if (raw.size != length or not np.isfinite(raw).all()
            or np.any(raw < 0) or np.any(raw != np.floor(raw))):
        raise ValueError(f"{name} must contain {length} nonnegative integer counts")
    if raw.sum() > np.iinfo(np.intp).max:
        raise ValueError("The total count is too large to represent in memory")
    return raw.astype(np.intp)


def _boyett(rows, columns, rng):
    total = int(rows.sum())
    if total == 0:
        return np.zeros((rows.size, columns.size), dtype=np.intp)
    labels = np.repeat(np.arange(columns.size), columns)
    shuffled = rng.permutation(labels)
    result = np.zeros((rows.size, columns.size), dtype=np.intp)
    start = 0
    for i, count in enumerate(rows):
        stop = start + int(count)
        result[i] = np.bincount(shuffled[start:stop], minlength=columns.size)
        start = stop
    return result


def _patefield(rows, columns, rng):
    remaining_columns = columns.astype(np.int64, copy=True)
    total = int(rows.sum())
    result = np.zeros((rows.size, columns.size), dtype=np.int64)
    for i in range(rows.size - 1):
        remaining_row = int(rows[i])
        remaining_total = total - int(rows[:i].sum())
        for j in range(columns.size - 1):
            good = int(remaining_columns[j])
            bad = remaining_total - good
            cell = int(rng.hypergeometric(good, bad, remaining_row))
            result[i, j] = cell
            remaining_columns[j] -= cell
            remaining_row -= cell
            remaining_total -= good
        result[i, -1] = remaining_row
        remaining_columns[-1] -= remaining_row
    result[-1] = remaining_columns
    return result
