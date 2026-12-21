"""Resampling approximation to the minimum volume ellipsoid estimator."""
import numpy as np
from scipy.stats import chi2
from ._common import (multivariate_data,probability,h_size,subset_indices,covariance,
                      mahalanobis_squared,scatter_result,RawReweighted)
from ._scatter import reweight_scatter


def mve(Y, *, bdp=None,h=None,nsamp=1000,conflev=.975,random_state=None):
    """Select the smallest candidate ellipsoid enclosing h observations.

    Each p+1-point subset supplies a center and covariance. Its ellipsoid is
    expanded to include h observations; selection minimizes log volume.
    This is the elemental-subset approximation, not an exact global solver.
    Returns (raw, reweighted); raw.radius_squared defines the selected
    ellipsoid before normal-model covariance calibration.
    """
    Y=multivariate_data(Y)
    n,p=Y.shape
    conflev=probability(conflev,"conflev")
    h=h_size(n,p,h,bdp,True)
    if h==n:
        raise ValueError("mve requires h<n for its normal-model scale calibration")
    best=None
    singular=0
    for seed in subset_indices(n,p+1,nsamp,random_state):
        try:
            loc=Y[seed].mean(axis=0)
            cov=covariance(Y[seed])
            md=mahalanobis_squared(Y,loc,cov)
            radius=float(np.partition(md,h-1)[h-1])
            if radius<=0:
                raise np.linalg.LinAlgError("Degenerate ellipsoid")
            objective=.5*(np.linalg.slogdet(cov)[1]+p*np.log(radius))
            if best is None or objective<best[0]:
                best=(objective,loc,cov,md,radius,seed)
        except np.linalg.LinAlgError:
            singular+=1
    if best is None:
        raise ValueError("No nonsingular ellipsoid candidate; increase nsamp or inspect data")
    objective,loc,cov,md,radius,seed=best
    selected=md<=radius*(1+1e-12)
    calibrated=cov*radius/chi2.ppf(h/n,p)
    raw=scatter_result("mve",Y,loc,calibrated,selected,conflev,h=h,bs=seed,
                       objective_logvolume=float(objective),radius_squared=radius,
                       candidate_cov=cov,singsub=singular)
    return RawReweighted(raw,reweight_scatter(Y,raw,conflev))
