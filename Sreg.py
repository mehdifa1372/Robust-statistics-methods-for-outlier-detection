"""Robust regression S-estimator."""
from ._common import regression_data, controls, integer, probability, regression_result, warn_convergence
from ._regression import robust_regression


def Sreg(y, X, *, bdp=.5, nsamp=500, intercept=True, conflev=.975,
         random_state=None, max_iter=100, tol=1e-7, bestr=5):
    """Minimize a Tukey-bisquare M-scale using multistart weighted regression.

    bdp is in (0,.5]; nsamp is a subset count or explicit zero-based subsets.
    beta includes the intercept first when intercept=True. The finite-sample
    attainable breakdown depends on n and p. Only bisquare loss is supported.
    Outputs include beta, scale, weights, standardized residuals, outliers,
    bs (winning elementary subset), converged and objective_history.
    """
    y, X = regression_data(y,X,intercept)
    max_iter,tol = controls(max_iter,tol)
    bdp = probability(bdp,"bdp",.5,True)
    conflev = probability(conflev,"conflev")
    bestr = integer(bestr,"bestr")
    fit, subset, singular, c1, _ = robust_regression(y,X,bdp,nsamp,random_state,max_iter,tol,bestr)
    beta, scale, obj, weights, converged, iterations, history = fit
    warn_convergence(converged,"Sreg")
    return regression_result("Sreg",X,y,beta,scale,weights,conflev,bs=subset,
                              singsub=singular,converged=converged,iterations=iterations,
                              objective=obj,objective_history=history,bdp=bdp,c=c1,rhofunc="bisquare")
