"""Joint robust M-location and scale with a Tukey loss."""
import numpy as np
from ._univariate import vector,configuration
from ._common import controls,Result,warn_convergence
from ._regression import refine


def Mlocsca(y,psifunc=None,initialmu=None,*,tol=1e-7,maxiter=200):
    """Joint Tukey location and scale, initialized at the median by default.

    Return location, scale, weights and convergence diagnostics. Reuses the
    intercept-only S objective with bracketed scale solves and damped descent.
    Unlike full S regression this is a single start, not a global search.
    Only the TB psifunc class is supported; no supplied initial scale is needed.
    """
    y=vector(y,"y");maxiter,tol=controls(maxiter,tol)
    _,c,kc=configuration(psifunc,scale=True)
    loc=float(np.median(y) if initialmu is None else initialmu)
    if not np.isfinite(loc):raise ValueError("initialmu must be finite")
    bdp=kc/(c*c/6)
    if len(y)*(1-bdp)<=1:raise ValueError("Insufficient data for this scale target")
    beta,scale,obj,w,converged,iterations,history=refine(y,np.ones((len(y),1)),np.array([loc]),c,bdp,maxiter,tol)
    warn_convergence(converged,"Mlocsca")
    return Result(location=float(beta[0]),scale=scale,weights=w,converged=converged,
                   iterations=iterations,objective=obj,objective_history=history)
