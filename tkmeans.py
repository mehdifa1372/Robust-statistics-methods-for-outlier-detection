"""Trimmed k-means clustering with multiple elementary starts."""
import numpy as np
from ._common import controls,subset_indices,Result,warn_convergence
from ._clustering import cluster_data


def tkmeans(Y,k,alpha=.05,*,nsamp=100,max_iter=100,tol=1e-8,random_state=None):
    """Minimize within-cluster squared distances after discarding floor(n*alpha).

    Labels ``idx`` are 0..k-1; trimmed points are -1. ``sigmaopt`` has shape
    (k,p,p).
    Every fitted group must contain at least two retained points.
    obj is SSE/(2*h), matching FSDA's final normalization; inertia is SSE.
    """
    Y,k,h=cluster_data(Y,k,alpha);n,p=Y.shape;max_iter,tol=controls(max_iter,tol)
    if h<2*k:raise ValueError("At least two retained observations per cluster are required")
    best=None;failed=0
    for seed in subset_indices(n,k,nsamp,random_state):
        means=Y[seed].copy();previous=None;history=[];converged=False;valid=True
        for iteration in range(1,max_iter+1):
            distances=np.sum((Y[:,None,:]-means[None,:,:])**2,axis=2)
            labels=np.argmin(distances,axis=1);d=distances[np.arange(n),labels]
            retained=np.argsort(d,kind="stable")[:h]
            assigned=labels.copy();assigned[np.setdiff1d(np.arange(n),retained)]=-1
            sizes=np.bincount(labels[retained],minlength=k)
            if np.any(sizes<2):valid=False;break
            newmeans=np.array([Y[assigned==j].mean(axis=0) for j in range(k)])
            objective=float(np.sum((Y[retained]-newmeans[labels[retained]])**2)/(2*h))
            history.append(objective)
            same=previous is not None and np.array_equal(previous,assigned)
            movement=np.linalg.norm(newmeans-means)/max(1.,np.linalg.norm(means))
            means=newmeans
            if same or (previous is not None and movement<tol):converged=True;break
            previous=assigned
        if not valid:failed+=1;continue
        distances=np.sum((Y[:,None,:]-means[None,:,:])**2,axis=2)
        labels=np.argmin(distances,axis=1);d=distances[np.arange(n),labels]
        retained=np.argsort(d,kind="stable")[:h]
        labels[np.setdiff1d(np.arange(n),retained)]=-1
        sizes=np.bincount(labels[labels>=0],minlength=k)
        if np.any(sizes<2):failed+=1;continue
        obj=float(d[retained].sum()/(2*h))
        if best is None or obj<best[0]:best=(obj,means.copy(),labels,distances,sizes,seed,converged,iteration,history)
    if best is None:raise ValueError("No valid k-cluster solution; increase nsamp, reduce k, or inspect data")
    obj,means,labels,D,sizes,seed,converged,iterations,history=best
    warn_convergence(converged,"tkmeans")
    covs=np.array([np.atleast_2d(np.cov(Y[labels==j],rowvar=False,ddof=1)) for j in range(k)])
    return Result(method="tkmeans",idx=labels,muopt=means,sigmaopt=covs,sizes=sizes,
                   weights=np.ones(k)/k,h=h,D=D,obj=obj,inertia=2*h*obj,bs=seed,
                   outliers=np.flatnonzero(labels==-1),converged=converged,iterations=iterations,
                   objective_history=np.asarray(history),failed_starts=failed)
