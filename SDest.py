"""Stahel-Donoho projection-outlyingness location/scatter estimator."""
import numpy as np
from scipy.stats import norm,chi2
from ._common import multivariate_data,subset_indices,probability,scatter_result,scatter_consistency
from ._rho import weight as tbweight,bdp_constant
from .Qn import Qn
from .Sn import Sn


def SDest(Y,*,nsamp=500,weight="mcd",projloc="median",projscale="mad",
          c="hdim",q=2.,nbp=.5,K=3.,conflev=.975,random_state=None):
    """Estimate location/scatter from maximum standardized projections.

    Finite directions are normals to hyperplanes through sampled p-point
    subsets (SVD of centered differences). This computes the same direction
    family as the upstream default jpcorr=0 but also handles planes through
    the origin. Only that direction family is implemented: no jpcorr/margin.
    projscale: 'mad' (FSDA dimension-adjusted order statistics), 'qn', 'sn',
    or 'std'. weight: 'mcd' (retain floor(n/2)), 'huber', 'tukey', or 'zch'.
    Return squared md, weights, outlyingness, maximizing directions and fitted
    loc/cov. Singular projection scales are skipped and counted explicitly.
    """
    Y=multivariate_data(Y);n,p=Y.shape
    conflev=probability(conflev,"conflev")
    if projloc not in ("median","mean") or projscale not in ("mad","qn","sn","std"):
        raise ValueError("Unsupported projloc/projscale")
    if weight not in ("mcd","huber","tukey","zch"):raise ValueError("Unsupported weight")
    if weight=="mcd" and n//2<=p:raise ValueError("mcd weighting requires floor(n/2)>p")
    if not np.isfinite(q) or q<=0 or not np.isfinite(K) or K<=0:raise ValueError("q and K must be positive")
    nbp=probability(nbp,"nbp",.5,True)
    if isinstance(c,str):
        if c not in ("hdim","sdim"):raise ValueError("c must be positive, 'hdim', or 'sdim'")
        cutoff=min(np.sqrt(chi2.ppf(.5,p)),4.) if c=="hdim" else np.sqrt(chi2.ppf(.95,p))
    else:
        cutoff=float(c)
        if not np.isfinite(cutoff) or cutoff<=0:raise ValueError("c must be positive")
    scores=np.zeros(n);maxdir=np.zeros((n,p));directions=[];skipped=0
    n1=int(np.ceil((n+p-1)/2))-1;n2=int(np.floor((n+p-1)/2))
    correction=norm.ppf(.5*(1+(n+p-1)/(2*n)))
    for seed in subset_indices(n,p,nsamp,random_state):
        D=Y[seed][1:]-Y[seed][0]
        if p>1 and np.linalg.matrix_rank(D)<p-1:
            skipped+=1;continue
        _,_,Vt=np.linalg.svd(D,full_matrices=True);direction=Vt[-1]
        projection=Y@direction
        center=np.median(projection) if projloc=="median" else projection.mean()
        residual=projection-center
        if projscale=="mad":
            ordered=np.sort(np.abs(residual));scale=(ordered[n1]+ordered[n2])/(2*correction)
        elif projscale=="qn":scale=Qn(projection)
        elif projscale=="sn":scale=Sn(projection)
        else:scale=np.std(projection,ddof=1)
        if scale<=0 or not np.isfinite(scale):skipped+=1;continue
        current=np.abs(residual)/scale;update=current>=scores
        scores[update]=current[update];maxdir[update]=direction
        directions.append(direction)
    if not directions:raise ValueError("No usable directions; increase nsamp or inspect degenerate data")
    factor=1.
    if weight=="mcd":
        w=np.zeros(n);w[np.argsort(scores,kind="stable")[:n//2]]=1
        factor=scatter_consistency((n//2)/n,p)
    elif weight=="huber":
        w=np.ones(n);outside=scores>cutoff;w[outside]=(cutoff/scores[outside])**q
    elif weight=="tukey":w=tbweight(scores,bdp_constant(nbp,p))
    else:
        depth=1/(1+scores);u=depth/np.median(depth)
        w=np.ones(n);mask=u<1
        w[mask]=(np.exp(-K*(1-u[mask])**2)-np.exp(-K))/(1-np.exp(-K))
    if w.sum()==0:raise ValueError("All SD weights vanished")
    loc=np.average(Y,axis=0,weights=w);R=Y-loc
    cov=factor*(R*w[:,None]).T@R/w.sum()
    return scatter_result("SDest",Y,loc,cov,w,conflev,outlyingness=scores,maxdir=maxdir,
                          directions=np.asarray(directions),skipped_directions=skipped,
                          weight_function=weight,projscale=projscale)
