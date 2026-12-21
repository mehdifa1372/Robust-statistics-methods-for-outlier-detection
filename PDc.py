"""Return (breakdown point, normal location efficiency) for power divergence."""
import numpy as np
from ._loss_calibration import Calibration

def PDc(alpha):
    """Return (breakdown point, normal location efficiency) for power divergence. Accepts scalars or arrays."""
    a=np.asarray(alpha,dtype=float)
    if not np.isfinite(a).all() or np.any(a<0):raise ValueError('alpha must be finite and nonnegative')
    b=-np.expm1(-.5*np.log1p(a));e=np.exp(1.5*np.log1p(2*a)-3*np.log1p(a))
    return Calibration(b.item() if a.ndim==0 else b,e.item() if a.ndim==0 else e)
