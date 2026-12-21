"""Monitor minimum Mahalanobis distances across random forward searches."""
import numpy as np

from ._common import Result, integer
from .FSMmmd import FSMmmd


def FSMmmdrs(Y, *, init=None, bsbsteps=None, nsimul=200, random_state=None,
             max_attempts=None):
    """Run random-start multivariate forward searches and collect their paths.

    Rows containing nonfinite values are omitted before the searches. Each
    start is a randomly selected ``p + 1``-row subset; singular starts are
    discarded and redrawn.

    Parameters
    ----------
    Y : array-like, shape (n, p)
        Multivariate observations.
    init : int, optional
        First subset size to monitor. Defaults to ``p + 1``.
    bsbsteps : int or array-like, optional
        Subset sizes at which to save membership. Zero or None saves the
        default schedule: every size when n <= 500, otherwise init and
        multiples of 100. Explicit values are subset sizes, not row indices.
    nsimul : int, default=200
        Number of valid random starts.
    random_state : int or Generator, optional
        Controls the starting subsets.
    max_attempts : int, optional
        Maximum starting subsets to try per valid search. Defaults to
        ``max(100, 20 * n)``.

    Returns
    -------
    Result
        ``mmdrs`` has subset size in column zero and one minimum-distance
        column per random start. ``BBrs`` stores sparse subset membership at
        ``bsbsteps``; row indices and stored values are zero-based. ``Y`` is
        the complete-case matrix, and ``units`` maps its rows to the input.
    """
    data = np.asarray(Y, dtype=float)
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError("Y must be a nonempty numeric matrix")
    units = np.flatnonzero(np.isfinite(data).all(axis=1))
    data = data[units]
    n, p = data.shape
    if n <= p + 1:
        raise ValueError("Need more complete observations than p + 1")
    if np.linalg.matrix_rank(data - data.mean(axis=0)) < p:
        raise ValueError("Complete observations must have full affine rank")
    nsimul = integer(nsimul, "nsimul")
    init = p + 1 if init is None else integer(init, "init")
    if init < p + 1 or init >= n:
        raise ValueError("init must be between p + 1 and n - 1")
    if max_attempts is None:
        max_attempts = max(100, 20 * n)
    max_attempts = integer(max_attempts, "max_attempts")

    if bsbsteps is None or (np.isscalar(bsbsteps) and bsbsteps == 0):
        if n <= 500:
            steps_to_save = np.arange(init, n + 1, dtype=int)
        else:
            steps_to_save = np.unique(np.r_[init, np.arange(100, n + 1, 100)]).astype(int)
            steps_to_save = steps_to_save[steps_to_save >= init]
    else:
        raw_steps = np.asarray(bsbsteps)
        if raw_steps.ndim == 0:
            raw_steps = raw_steps.reshape(1)
        if raw_steps.ndim != 1 or not np.issubdtype(raw_steps.dtype, np.number):
            raise ValueError("bsbsteps must be zero or a vector of subset sizes")
        if not np.isfinite(raw_steps).all() or np.any(raw_steps != np.floor(raw_steps)):
            raise ValueError("bsbsteps must contain integer subset sizes")
        steps_to_save = raw_steps.astype(int)
        if np.any(steps_to_save < init) or np.any(steps_to_save > n):
            raise ValueError("bsbsteps values must be between init and n")
        steps_to_save = np.unique(steps_to_save)

    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    mmdrs = np.column_stack((np.arange(init, n, dtype=int), np.full((n - init, nsimul), np.nan)))
    BBrs = np.full((n, len(steps_to_save), nsimul), np.nan)
    for run in range(nsimul):
        fit = None
        for _ in range(max_attempts):
            subset = rng.choice(n, p + 1, replace=False)
            try:
                fit = FSMmmd(data, subset, init=init)
                break
            except (ValueError, np.linalg.LinAlgError):
                continue
        if fit is None:
            raise RuntimeError(
                f"Could not find a nonsingular initial subset for random start {run + 1}; "
                "inspect duplicate or rank-deficient observations"
            )

        if not np.array_equal(fit.mmd[:, 0], mmdrs[:, 0]):
            raise RuntimeError("Forward-search path did not cover the requested monitoring sizes")
        mmdrs[:, run + 1] = fit.mmd[:, 1]
        for column, step in enumerate(steps_to_save):
            path_column = step - init
            if path_column < fit.BB.shape[1]:
                selected = np.flatnonzero(np.isfinite(fit.BB[:, path_column]))
                BBrs[selected, column, run] = selected
    return Result(BBrs=BBrs, mmdrs=mmdrs, Y=data, units=units,
                  bsbsteps=steps_to_save, nsimul=nsimul, init=init)
