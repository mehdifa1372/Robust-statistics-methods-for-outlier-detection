"""Experimental multivariate Forward Search and envelope monitoring."""
import warnings
import numpy as np
from .mcd import mcd
from ._common import (multivariate_data,probability,covariance,mahalanobis_squared,
                      scatter_consistency,scatter_result,ExperimentalMethodWarning)
from ._forward import multivariate_envelope,starting_subset,monitor_start


def FSM(Y,*,nsamp=500,random_state=None,initial_subset=None,init=None,
        signal_prob=.999,conflev=.975):
    """Run multivariate Forward Search from a robust MCD starting subset.

    EXPERIMENTAL: first pointwise-envelope crossing replaces FSDA's full
    automatic signal/rescaling rules. This is not a parity port of FSM.
    Each step recomputes location/scatter and selects the m+1 smallest squared
    Mahalanobis distances. monitoring columns are [m,min_distance,envelope];
    min_distance and envelope are UNSQUARED, while result.md is SQUARED.
    The complete search path is returned. No familywise error guarantee is made.
    """
    warnings.warn("FSM uses experimental first-envelope-crossing detection; not FSDA FSM parity",ExperimentalMethodWarning,stacklevel=2)
    Y=multivariate_data(Y)
    n,p=Y.shape
    conflev=probability(conflev,"conflev")
    signal_prob=probability(signal_prob,"signal_prob")
    if n<p+3:
        raise ValueError("Forward multivariate search requires n >= p+3")
    if initial_subset is None:
        initial=mcd(Y,nsamp=nsamp,random_state=random_state).raw
        subset=np.sort(initial.bs)
    else:
        subset=starting_subset(initial_subset,n,p)
    init=monitor_start(init,n,p,len(subset))
    monitor,locations,covariances,subsets=[],[],[],[]
    signal=None
    selected_fit=None
    for m in range(len(subset),n+1):
        loc=Y[subset].mean(axis=0)
        cov=covariance(Y[subset])
        md=mahalanobis_squared(Y,loc,cov)
        subsets.append(subset.copy())
        locations.append(loc.copy())
        covariances.append(cov.copy())
        if m==n:
            if selected_fit is None:
                selected_fit=(loc,cov,subset.copy())
            break
        outside=np.setdiff1d(np.arange(n),subset)
        minimum=float(np.sqrt(md[outside].min()))
        envelope=float(multivariate_envelope(n,p,m,signal_prob))
        monitor.append((m,minimum,envelope))
        if signal is None and m>=init and minimum>envelope:
            signal=m
            selected_fit=(loc,cov*scatter_consistency(m/n,p),subset.copy())
        subset=np.sort(np.argsort(md,kind="stable")[:m+1])
    loc,cov,selected=selected_fit
    out=scatter_result("FSM-experimental",Y,loc,cov,np.isin(np.arange(n),selected),conflev,
                       experimental=True,detection_rule="first_pointwise_envelope_crossing",
                       signal_step=signal,signal_prob=signal_prob,init=init,subset=selected,
                       monitoring=np.asarray(monitor),location_path=np.asarray(locations),
                       covariance_path=np.asarray(covariances),subset_path=subsets)
    out["distance_outliers"]=out.outliers.copy()
    out["outliers"]=np.setdiff1d(np.arange(n),selected) if signal is not None else np.array([],dtype=int)
    return out
