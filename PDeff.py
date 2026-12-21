"""Return alpha for power-divergence normal location efficiency; eff=1 gives zero."""
import numpy as np
from ._loss_calibration import Calibration

def PDeff(eff):
    """Return alpha for power-divergence normal location efficiency; eff=1 gives zero. Accepts scalars or arrays."""
    e=np.asarray(eff,dtype=float)
    if not np.isfinite(e).all() or np.any(e<=0) or np.any(e>1):raise ValueError('eff must lie in (0,1]')
    f=e**(2/3);q=-np.expm1((2/3)*np.log(e));a=(q+np.sqrt(q))/f
    return a.item() if a.ndim==0 else a
