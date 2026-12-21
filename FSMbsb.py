"""Subset membership monitoring in multivariate Forward Search."""
from ._search_paths import multivariate_path


def FSMbsb(Y,bsb,*,init=None):
    """Return (Un,BB), sharing the FSMmmd search; all indices are zero-based.

    BB uses NaN for nonmembers; zero is a valid member index. Un contains the
    next subset size and all entering units. No GUI, missing-data or detector.
    """
    out=multivariate_path(Y,bsb,init)
    return out.Un,out.BB
