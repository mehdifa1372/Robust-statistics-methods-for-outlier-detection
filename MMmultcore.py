"""Fixed-scale Tukey MM multivariate refinement from a supplied starting fit."""
import numpy as np
from ._common import multivariate_data,controls,probability,shape_matrix,mahalanobis_squared,scatter_result,relative_change,warn_convergence
from ._rho import rho,weight,efficiency_constant


def MMmultcore(Y,loc0,shape0,auxscale,*,eff=.95,conflev=.975,max_iter=100,tol=1e-7):
    """Refine location and determinant-one shape at fixed auxscale.

    shape0 must be symmetric positive definite with determinant one; the
    function rejects, rather than silently renormalizes, another shape.
    eff calibrates LOCATION efficiency; no effshape mode. A current-centered
    covariance update replaces the stale-centered matrix in the inspected
    upstream loop. No S initialization is performed in this core function.
    """
    Y=multivariate_data(Y);p=Y.shape[1];max_iter,tol=controls(max_iter,tol)
    conflev=probability(conflev,"conflev");eff=probability(eff,"eff")
    loc=np.asarray(loc0,dtype=float).reshape(-1).copy();shape=np.asarray(shape0,dtype=float).copy();scale=float(auxscale)
    if loc.shape!=(p,) or shape.shape!=(p,p) or not np.isfinite(loc).all() or not np.isfinite(shape).all():
        raise ValueError("loc0 and shape0 must be finite and match Y dimensions")
    if not np.allclose(shape,shape.T,rtol=1e-10,atol=1e-14):raise ValueError("shape0 must be symmetric")
    np.linalg.cholesky(shape)
    if abs(np.linalg.slogdet(shape)[1])>1e-6:raise ValueError("shape0 must have determinant one")
    if not np.isfinite(scale) or scale<=0:raise ValueError("auxscale must be positive")
    c=efficiency_constant(eff,p)
    distances=np.sqrt(mahalanobis_squared(Y,loc,shape));obj=float(np.mean(rho(distances/scale,c)))
    history=[obj];converged=False
    for iteration in range(1,max_iter+1):
        w=weight(distances/scale,c)
        if np.count_nonzero(w)<=p:break
        locnew=np.average(Y,axis=0,weights=w);R=Y-locnew
        try:shapenew=shape_matrix((R*w[:,None]).T@R)
        except np.linalg.LinAlgError:break
        dnew=np.sqrt(mahalanobis_squared(Y,locnew,shapenew));newobj=float(np.mean(rho(dnew/scale,c)))
        if newobj>obj+1e-12*max(1,obj):break
        change=max(relative_change(shape,shapenew),np.linalg.norm(locnew-loc)/scale)
        loc,shape,distances,obj=locnew,shapenew,dnew,newobj;history.append(obj)
        if change<tol:converged=True;break
    warn_convergence(converged,"MMmultcore")
    return scatter_result("MMmultcore",Y,loc,scale**2*shape,weight(distances/scale,c),conflev,
                          shape=shape,scale=scale,eff=eff,c=c,converged=converged,iterations=iteration,
                          objective=obj,objective_history=np.asarray(history))
