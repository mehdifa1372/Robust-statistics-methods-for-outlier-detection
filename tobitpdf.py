"""Evaluate the density and censoring masses of a censored normal variable."""
import numpy as np
from ._tobit import pdf


def tobitpdf(x, mu=0, sigma=1, left=0, right=np.inf):
    """Return the interior normal density and point masses at censoring limits."""
    return pdf(x, mu, sigma, left, right)
