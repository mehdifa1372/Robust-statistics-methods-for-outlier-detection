"""Fixed-scale Tukey MM regression refinement from a supplied starting fit."""
import numpy as np
from ._common import regression_data,controls,probability,least_squares,relative_change,regression_result,warn_convergence
from ._rho import rho,weight,efficiency_constant


def MMregcore(y,X,beta0,auxscale,*,eff=.95,intercept=True,conflev=.975,max_iter=100,tol=1e-7):
    """Refine coefficients at fixed auxscale; no initial S-estimation is run.

    beta0 must match the design, including its intercept when intercept=True.
    Only Tukey bisquare and location/regression efficiency are supported.
    The quality and breakdown properties of the supplied starting fit remain
    the caller's responsibility. The robust loss never increases from beta0.
    """
    y,X=regression_data(y,X,intercept);max_iter,tol=controls(max_iter,tol)
    conflev=probability(conflev,"conflev");eff=probability(eff,"eff")
    beta=np.asarray(beta0,dtype=float).reshape(-1).copy();scale=float(auxscale)
    if beta.shape!=(X.shape[1],) or not np.isfinite(beta).all() or not np.isfinite(scale) or scale<0:
        raise ValueError("beta0 must match the design; auxscale must be finite and nonnegative")
    c=efficiency_constant(eff)
    if scale==0:
        eps=100*np.finfo(float).eps*max(np.max(np.abs(y)),np.finfo(float).tiny)
        weights=np.abs(y-X@beta)<=eps
        if not weights.any():raise ValueError("Zero scale but no observations fit beta0")
        return regression_result("MMregcore",X,y,beta,0,weights,conflev,converged=True,
                                  iterations=0,eff=eff,c=c,objective=0.,objective_history=np.array([0.]))
    objective=float(np.mean(rho((y-X@beta)/scale,c)));history=[objective];converged=False
    for iteration in range(1,max_iter+1):
        weights=weight((y-X@beta)/scale,c)
        try:newbeta=least_squares(X,y,weights)
        except np.linalg.LinAlgError:break
        newobj=float(np.mean(rho((y-X@newbeta)/scale,c)))
        if newobj>objective+1e-12*max(1,objective):break
        change=relative_change(beta,newbeta);beta,objective=newbeta,newobj;history.append(objective)
        if change<tol:converged=True;break
    warn_convergence(converged,"MMregcore")
    return regression_result("MMregcore",X,y,beta,scale,weight((y-X@beta)/scale,c),conflev,
                              converged=converged,iterations=iteration,eff=eff,c=c,
                              objective=objective,objective_history=np.asarray(history))
