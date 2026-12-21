"""Robust regression tau-estimator using two Tukey losses."""
from ._common import regression_data, controls, integer, probability, regression_result, warn_convergence
from ._regression import robust_regression


def Taureg(y, X, *, bdp=.5, eff=.95, nsamp=500, intercept=True,
           conflev=.975, random_state=None, max_iter=100, tol=1e-7, bestr=5):
    """Minimize a normal-consistent tau scale using multistart IRWLS.

    The first loss sets the M-scale breakdown target. The second loss uses
    FSDA's TBeff calibration; eff is that calibration input, not a separately
    verified finite-sample efficiency of the resulting tau estimator.
    scale is the tau scale; mscale is the auxiliary S/M-scale.
    """
    y,X=regression_data(y,X,intercept)
    max_iter,tol=controls(max_iter,tol)
    bdp=probability(bdp,"bdp",.5,True)
    eff=probability(eff,"eff")
    conflev=probability(conflev,"conflev")
    bestr=integer(bestr,"bestr")
    fit,subset,singular,c1,c2=robust_regression(y,X,bdp,nsamp,random_state,max_iter,tol,bestr,eff)
    beta,mscale,tauscale,weights,converged,iterations,history=fit
    warn_convergence(converged,"Taureg")
    return regression_result("Taureg",X,y,beta,tauscale,weights,conflev,mscale=mscale,
                              bs=subset,singsub=singular,converged=converged,iterations=iterations,
                              objective=tauscale,objective_history=history,bdp=bdp,eff=eff,c1=c1,c2=c2)
