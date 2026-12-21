"""Trimmed Gaussian clustering with a joint eigenvalue-ratio constraint."""
import numpy as np
from ._common import controls,integer,Result,warn_convergence
from ._clustering import cluster_data,constrain,cluster_scores


def tclust(Y,k,alpha=.05,restrfactor=12.,*,nsamp=100,mixt=0,equalweights=False,
           max_iter=100,tol=1e-7,random_state=None):
    """Fit trimmed Gaussian classification (mixt=0) or mixture likelihood (mixt=2).

    Joint eigenvalue restriction max(all eigenvalues)/min(all eigenvalues) <=
    restrfactor prevents collapse. Supports finite scalar eigenvalue restriction
    only: no determinant/GPCM restrictions, mixt=1, warm starts, or model-selection
    statistics. Starts use k disjoint random (p+1)-point groups. Empty-cluster
    starts are rejected, rather than silently reducing the requested k.
    idx is 0..k-1, -1 for trimmed rows; sigmaopt has shape (k,p,p).
    postprob rows sum to one for retained rows and zero for trimmed rows.
    obj is the retained log likelihood; higher is better.
    """
    Y,k,h=cluster_data(Y,k,alpha);n,p=Y.shape
    max_iter,tol=controls(max_iter,tol);nsamp=integer(nsamp,"nsamp")
    restrfactor=float(restrfactor)
    if not np.isfinite(restrfactor) or restrfactor<1:raise ValueError("restrfactor must be finite and >=1")
    if mixt not in (0,2):raise ValueError("This release supports mixt=0 or mixt=2")
    if n<k*(p+1) or h<k*(p+1):raise ValueError("Require at least k*(p+1) available and retained observations")
    if np.linalg.matrix_rank(Y-Y.mean(axis=0))<p:raise ValueError("Y must have full affine rank")
    rng=np.random.default_rng(random_state);best=None;fullsol=np.full(nsamp,np.nan);failed=0
    for start in range(nsamp):
        seed=rng.choice(n,k*(p+1),replace=False).reshape(k,p+1)
        means=np.array([Y[s].mean(axis=0) for s in seed])
        covs=np.array([(Y[s]-mu).T@(Y[s]-mu)/(p+1) for s,mu in zip(seed,means)])
        weights=np.ones(k)/k;converged=False;history=[]
        try:
            covs=constrain(covs,np.ones(k),restrfactor)
            state=cluster_scores(Y,means,covs,weights,h,mixt==2,equalweights)
            history=[state[0]]
            for iteration in range(1,max_iter+1):
                obj,labels,retained,R,_,_=state
                sizes=R.sum(axis=0)
                if np.any(sizes<=1e-10):raise np.linalg.LinAlgError("Empty cluster")
                newmeans=R.T@Y/sizes[:,None]
                newcovs=np.array([((Y-mu)*R[:,j,None]).T@(Y-mu)/sizes[j] for j,mu in enumerate(newmeans)])
                newcovs=constrain(newcovs,sizes,restrfactor)
                newweights=np.ones(k)/k if equalweights else sizes/h
                newstate=cluster_scores(Y,newmeans,newcovs,newweights,h,mixt==2,equalweights)
                if newstate[0]<obj-1e-9*max(1.,abs(obj)):break
                gain=newstate[0]-obj
                means,covs,weights,state=newmeans,newcovs,newweights,newstate
                history.append(state[0])
                if gain<=tol*max(1.,abs(obj)):
                    converged=True;break
            obj,labels,retained,R,post,_=state
            if np.any(R.sum(axis=0)<=1e-10):raise np.linalg.LinAlgError("Empty cluster")
            fullsol[start]=obj
            if best is None or obj>best[0]:
                best=(obj,means.copy(),covs.copy(),weights.copy(),state,seed,converged,iteration,np.asarray(history))
        except np.linalg.LinAlgError:
            failed+=1
    if best is None:raise ValueError("No valid constrained clustering solution; increase nsamp or reduce k")
    obj,means,covs,weights,state,seed,converged,iterations,history=best
    _,labels,retained,R,post,logjoint=state
    labels=labels.copy();post=post.copy();trimmed=np.setdiff1d(np.arange(n),retained)
    labels[trimmed]=-1;post[trimmed]=0
    warn_convergence(converged,"tclust")
    return Result(method="tclust",idx=labels,muopt=means,sigmaopt=covs,weights=weights,
                   postprob=post,cluster_mass=R.sum(axis=0),sizes=np.bincount(labels[labels>=0],minlength=k),
                   h=h,obj=obj,bs=seed,outliers=trimmed,mixt=mixt,equalweights=bool(equalweights),
                   restrfactor=restrfactor,converged=converged,iterations=iterations,
                   objective_history=history,fullsol=fullsol,failed_starts=failed)
