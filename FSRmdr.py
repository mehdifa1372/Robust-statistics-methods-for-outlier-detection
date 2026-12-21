"""Forward regression minimum deletion residual monitoring."""
from typing import NamedTuple
import numpy as np
from ._search_paths import regression_path


class RegressionMonitoring(NamedTuple):
    mdr:np.ndarray
    Un:np.ndarray
    BB:np.ndarray
    Bols:np.ndarray
    S2:np.ndarray


def FSRmdr(y,X,bsb,*,intercept=True,init=None):
    """Return (mdr,Un,BB,Bols,S2) from an explicit ZERO-BASED starting subset.

    mdr columns: [m,minimum externally studentized deletion residual]. Bols:
    [m,coefficients...]. S2: [m,raw residual variance,R-squared]. BB stores
    zero-based indices for members, NaN otherwise. Un lists the next subset
    size and all entrants, padded with NaN. Start may have p rows; monitoring
    begins at >=p+1.
    """
    out=regression_path(y,X,bsb,intercept,init)
    return RegressionMonitoring(out.mdr,out.Un,out.BB,out.Bols,out.S2)
