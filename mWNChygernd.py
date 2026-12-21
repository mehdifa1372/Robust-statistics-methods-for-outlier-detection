"""Generate random variates from a multivariate Wallenius urn model."""

import numpy as np

from ._common import integer
from ._multivariate_wallenius import multivariate_wallenius_rvs


def mWNChygernd(m, w, n, ntrials=1, accuracy=1e-8, *, random_state=None):
    """Draw color-count vectors by sequential weighted sampling without replacement.

    One vector is returned when ``ntrials`` is one. For larger values, the
    result has shape ``(ntrials, len(m))``. ``accuracy`` is retained for
    interface compatibility; the sequential sampling algorithm is exact.
    """
    if accuracy is not None:
        try:
            valid_accuracy = np.isfinite(float(accuracy)) and float(accuracy) > 0
        except (TypeError, ValueError):
            valid_accuracy = False
        if not valid_accuracy:
            raise ValueError("accuracy must be finite and positive")
    ntrials = integer(ntrials, "ntrials")
    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    samples = multivariate_wallenius_rvs(m, w, n, ntrials, rng)
    return samples[0] if ntrials == 1 else samples
