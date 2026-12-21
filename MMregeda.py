"""MM regression efficiency sweep with one shared S initialization."""
from .Sreg import Sreg
from .MMregcore import MMregcore
from ._common import regression_data
from ._rho import efficiency_constant
from ._sweeps import grid,regression_sweep


def MMregeda(y,X,*,eff=(.5,.7,.85,.95,.99),bdp=.5,nsamp=300,intercept=True,conflev=.975,
             random_state=None,max_iter=100,tol=1e-7,bestr=5):
    """Return Beta rows [eff, coefficients...] and n-by-grid diagnostics.

    All fits use one fixed S scale/start. Only bisquare loss; FSDA's robust
    t statistics/covrob modes are omitted. Inspect initial.converged too.
    """
    y,X=regression_data(y,X,intercept);values=grid(eff,"eff")
    initial=Sreg(y,X,bdp=bdp,nsamp=nsamp,intercept=False,conflev=conflev,
                  random_state=random_state,max_iter=max_iter,tol=tol,bestr=bestr)
    if any(efficiency_constant(e)<initial.c for e in values):raise ValueError("An MM cutoff is below the S cutoff")
    fits=[MMregcore(y,X,initial.beta,initial.scale,eff=e,intercept=False,conflev=conflev,max_iter=max_iter,tol=tol) for e in values]
    out=regression_sweep("MMregeda","eff",values,fits,len(y));out.initial=initial;out.auxscale=initial.scale
    return out
