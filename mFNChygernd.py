"""Generate multivariate Fisher noncentral hypergeometric variates."""

import numpy as np

from ._common import integer
from ._multivariate_fisher import multivariate_fisher_rvs


def mFNChygernd(m, w, n, ntrials=1, accuracy=1e-10, *, random_state=None):
    """Draw count vectors from a multivariate Fisher urn model.

    The result is one count vector when ``ntrials`` is one, or a
    ``(ntrials, len(m))`` matrix otherwise. ``accuracy`` is accepted for
    interface compatibility; sampling uses exact dynamic programming over
    the finite outcome support.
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
    samples = multivariate_fisher_rvs(m, w, n, ntrials, rng)
    return samples[0] if ntrials == 1 else samples
