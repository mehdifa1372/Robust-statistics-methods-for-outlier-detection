"""Return alpha for power-divergence breakdown points in [0,.5]."""
import numpy as np
from ._loss_calibration import Calibration

def PDbdp(bdp):
    """Return alpha for power-divergence breakdown points in [0,.5]. Accepts scalars or arrays."""
    b=np.asarray(bdp,dtype=float)
    if not np.isfinite(b).all() or np.any(b<0) or np.any(b>.5):raise ValueError('bdp must lie in [0,.5]')
    a=np.expm1(-2*np.log1p(-b))
    return a.item() if a.ndim==0 else a
