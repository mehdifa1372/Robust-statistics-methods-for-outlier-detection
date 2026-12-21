"""Evaluate multivariate Wallenius noncentral hypergeometric probabilities."""

import numpy as np

from ._multivariate_wallenius import multivariate_wallenius_pdf


def mWNChygepdf(x, m, w, accuracy=1e-8):
    """Return outcome probabilities under sequential weighted urn sampling.

    ``x`` may be one color-count vector or a matrix of evaluation points.
    Each row is evaluated at its own total number of draws. The finite sum
    over draw orders is evaluated exactly by dynamic programming; ``accuracy``
    is accepted for compatibility and must be positive when provided.
    """
    if accuracy is not None:
        try:
            valid_accuracy = np.isfinite(float(accuracy)) and float(accuracy) > 0
        except (TypeError, ValueError):
            valid_accuracy = False
        if not valid_accuracy:
            raise ValueError("accuracy must be finite and positive")
    return multivariate_wallenius_pdf(x, m, w)
