"""Subset membership monitoring in forward regression."""
from ._search_paths import regression_path


def FSRbsb(y,X,bsb,*,intercept=True,init=None):
    """Return (Un,BB) with zero-based membership indices and NaN padding.

    Uses the same numerical search as FSRmdr. Un contains all newly entering
    units; BB columns correspond to monitored subset sizes through n.
    """
    out=regression_path(y,X,bsb,intercept,init)
    return out.Un,out.BB
