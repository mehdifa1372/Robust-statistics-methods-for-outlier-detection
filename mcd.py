"""Minimum covariance determinant through multistart concentration steps."""
import numpy as np
from ._common import (multivariate_data, controls, integer, probability, h_size,
                      subset_indices,covariance,scatter_result,scatter_consistency,
                      RawReweighted,warn_convergence)
from ._scatter import csteps,reweight_scatter,finite_factor


def mcd(Y, *, bdp=None, h=None, nsamp=500, conflev=.975,
        random_state=None,max_iter=100,tol=1e-7,bestr=5,smallsamplecor=True):
    """Estimate robust location/covariance and a one-step reweighted fit.

    Returns (raw, reweighted). Each result has loc, cov, md (SQUARED distances),
    weights and zero-based outliers. Default h=floor((n+p+1)/2). With h=n,
    raw is the classical mean and unbiased sample covariance.

    The normal reference model, unrestricted scatter and chi-square outlier
    thresholds are implemented. FSDA's modelT, restrfactor and beta thresholds
    are not supported. Multistart C-steps find a local candidate minimum.
    """
    Y=multivariate_data(Y)
    n,p=Y.shape
    max_iter,tol=controls(max_iter,tol)
    bestr=integer(bestr,"bestr")
    conflev=probability(conflev,"conflev")
    h=h_size(n,p,h,bdp,True)
    candidates=[]
    singular=0
    if h==n:
        loc,cov,subset=Y.mean(axis=0),covariance(Y),np.arange(n)
        obj=float(np.linalg.slogdet(cov)[1])
        converged,iterations,history=True,0,[obj]
    elif p==1:
        order=np.argsort(Y[:,0],kind="stable")
        for j in range(n-h+1):
            subset=order[j:j+h]
            try:
                cov=covariance(Y[subset])
                candidates.append((float(cov[0,0]),subset,cov))
            except np.linalg.LinAlgError:
                continue
        if not candidates:
            raise ValueError("All univariate MCD windows are degenerate")
        _,subset,cov=min(candidates,key=lambda item:item[0])
        loc=Y[subset].mean(axis=0)
        obj=float(np.linalg.slogdet(cov)[1])
        converged,iterations,history=True,0,[obj]
    else:
        for seed in subset_indices(n,p+1,nsamp,random_state):
            try:
                loc,cov=Y[seed].mean(axis=0),covariance(Y[seed])
                fit=csteps(Y,loc,cov,h,3,tol)
                candidates.append(fit)
                candidates.sort(key=lambda item:item[3])
                del candidates[bestr:]
            except np.linalg.LinAlgError:
                singular+=1
        if not candidates:
            raise ValueError("No nonsingular scatter candidate; increase nsamp or inspect data")
        fits=[csteps(Y,fit[0],fit[1],h,max_iter,tol) for fit in candidates]
        loc,cov,subset,obj,converged,iterations,history=min(fits,key=lambda item:item[3])
        warn_convergence(converged,"mcd")
    factor=scatter_consistency(h/n,p)
    if smallsamplecor:
        factor*=finite_factor(n,p,h/n)
    raw=scatter_result("mcd",Y,loc,cov*factor,np.isin(np.arange(n),subset),conflev,
                       h=h,bs=subset,objective_logdet=obj,objective_history=np.asarray(history),
                       consistency_factor=factor,converged=converged,iterations=iterations,singsub=singular)
    rewfactor=finite_factor(n,p,h/n,True) if smallsamplecor else 1.0
    return RawReweighted(raw,reweight_scatter(Y,raw,conflev,rewfactor))
