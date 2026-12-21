"""Evaluate multivariate Fisher noncentral hypergeometric probabilities."""

import numpy as np

from ._multivariate_fisher import multivariate_fisher_pdf


def mFNChygepdf(x, m, w, accuracy=1e-8):
    """Return the probability of one or more multivariate count outcomes.

    ``x`` is a color-count vector or a matrix with one outcome per row;
    ``m`` gives the initial color counts and ``w`` gives positive color
    weights. Each outcome is evaluated at its own total sample size.
    ``accuracy`` is accepted for interface compatibility; this implementation
    evaluates the finite probability sum in log space.
    """
    if accuracy is not None:
        try:
            valid_accuracy = np.isfinite(float(accuracy)) and float(accuracy) > 0
        except (TypeError, ValueError):
            valid_accuracy = False
        if not valid_accuracy:
            raise ValueError("accuracy must be finite and positive")
    return multivariate_fisher_pdf(x, m, w)
