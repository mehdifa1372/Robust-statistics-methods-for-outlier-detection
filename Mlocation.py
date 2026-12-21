"""Fixed-scale robust M-estimation of location."""
import numpy as np
from ._univariate import vector,configuration,location_weights
from ._common import controls,warn_convergence,Result


def Mlocation(y,psifunc=None,scaleest=None,initialmu=None,*,tol=1e-7,maxiter=200,full_output=False):
    """Estimate location by IRWLS at a fixed MAD-based or supplied scale.

    Supports Tukey ('TB', default c about 4.685) and Huber ('HU', default 1.345)
    through psifunc={'class':'HU','c1':1.345}. Default output is a float;
    full_output=True returns location, scale, weights, iterations, converged.
    A zero MAD with nonconstant data requires an explicit positive scaleest.
    """
    y=vector(y,"y");maxiter,tol=controls(maxiter,tol)
    kind,c,_=configuration(psifunc)
    loc=float(np.median(y) if initialmu is None else initialmu)
    scale=float(np.median(np.abs(y-np.median(y)))/.6745 if scaleest is None else scaleest)
    if not np.isfinite(loc) or not np.isfinite(scale) or scale<0:
        raise ValueError("Initial location and scale must be finite; scale must be nonnegative")
    if scale==0:
        if not np.all(y==y[0]):
            raise ValueError("Zero initial scale with nonconstant data; supply scaleest>0")
        out=Result(location=float(y[0]),scale=0.,weights=np.ones(len(y)),converged=True,iterations=0)
        return out if full_output else out.location
    converged=False
    for iteration in range(1,maxiter+1):
        w=location_weights((y-loc)/scale,kind,c)
        if w.sum()==0:
            raise ValueError("All location weights are zero; change initialmu or scaleest")
        newloc=float(np.average(y,weights=w))
        change=abs(newloc-loc)/scale;loc=newloc
        if change<tol:
            converged=True;break
    warn_convergence(converged,"Mlocation")
    out=Result(location=loc,scale=scale,weights=location_weights((y-loc)/scale,kind,c),
               converged=converged,iterations=iteration)
    return out if full_output else out.location
