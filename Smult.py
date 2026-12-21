"""Multivariate S-estimation of location and scatter."""
import numpy as np
from ._common import (multivariate_data,controls,integer,probability,subset_indices,
                      covariance,shape_matrix,scatter_result,warn_convergence)
from ._rho import bdp_constant
from ._scatter import refine_s


def Smult(Y, *, bdp=.5,nsamp=500,conflev=.975,random_state=None,
          max_iter=100,tol=1e-7,bestr=5):
    """Minimize Tukey M-scale over location and determinant-one shape matrices.

    cov = scale**2 * shape. Output md contains squared Mahalanobis distances.
    The implementation uses exact bracketed M-scale solves and multistart
    weighted location/scatter refinement. Singular candidates are discarded;
    globally rank-deficient data are rejected, never silently regularized.
    """
    Y=multivariate_data(Y)
    n,p=Y.shape
    max_iter,tol=controls(max_iter,tol)
    bestr=integer(bestr,"bestr")
    bdp=probability(bdp,"bdp",.5,True)
    conflev=probability(conflev,"conflev")
    c=bdp_constant(bdp,p)
    candidates=[]
    singular=0
    for seed in subset_indices(n,p+1,nsamp,random_state):
        try:
            loc=Y[seed].mean(axis=0)
            shape=shape_matrix(covariance(Y[seed]))
            fit=refine_s(Y,loc,shape,c,bdp,3,tol)
            candidates.append((fit,seed))
            candidates.sort(key=lambda item:item[0][2])
            del candidates[bestr:]
        except np.linalg.LinAlgError:
            singular+=1
    if not candidates:
        raise ValueError("No nonsingular S candidate; increase nsamp or inspect data")
    fits=[]
    for fit,seed in candidates:
        try:
            fits.append((refine_s(Y,fit[0],fit[1],c,bdp,max_iter,tol),seed))
        except np.linalg.LinAlgError:
            continue
    if not fits:
        raise ValueError("All S refinements became singular")
    fit,seed=min(fits,key=lambda item:item[0][2])
    loc,shape,scale,w,converged,iterations,history=fit
    warn_convergence(converged,"Smult")
    return scatter_result("Smult",Y,loc,scale**2*shape,w,conflev,shape=shape,scale=scale,
                          c=c,bdp=bdp,bs=seed,singsub=singular,converged=converged,
                          iterations=iterations,objective_history=history)
