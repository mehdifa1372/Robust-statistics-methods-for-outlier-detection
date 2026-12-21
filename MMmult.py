"""S-initialized Tukey MM estimator."""
from .Smult import Smult
from .MMmultcore import MMmultcore
from ._rho import efficiency_constant
from ._common import probability


def MMmult(Y,*,bdp=.5,eff=.95,nsamp=500,conflev=.975,random_state=None,max_iter=100,tol=1e-7,bestr=5):
    """Refine S location/shape at fixed S scale; eff targets location efficiency.

    cov = initial.scale**2 * shape with determinant-one shape. Only Tukey loss
    and location-efficiency calibration are implemented, not effshape. Inspect
    both converged and initial.converged. Compatible with the previous pilot.
    """
    eff=probability(eff,"eff")
    initial=Smult(Y,bdp=bdp,nsamp=nsamp,conflev=conflev,random_state=random_state,
                  max_iter=max_iter,tol=tol,bestr=bestr)
    if efficiency_constant(eff,initial.loc.size)<initial.c:raise ValueError("MM cutoff below S cutoff; increase eff")
    out=MMmultcore(Y,initial.loc,initial.shape,initial.scale,eff=eff,conflev=conflev,max_iter=max_iter,tol=tol)
    out.method="MMmult";out.initial=initial
    return out
