"""S-initialized Tukey MM estimator."""
from .Sreg import Sreg
from .MMregcore import MMregcore
from ._rho import efficiency_constant
from ._common import probability


def MMreg(y,X,*,bdp=.5,eff=.95,nsamp=500,intercept=True,conflev=.975,
          random_state=None,max_iter=100,tol=1e-7,bestr=5):
    """Fit S regression then refine beta at its fixed robust scale.

    eff is normal-model regression efficiency. The S fit is returned as initial.
    Inspect both converged and initial.converged. Only Tukey loss is supported.
    beta includes the intercept first when intercept=True.
    """
    eff=probability(eff,"eff")
    initial=Sreg(y,X,bdp=bdp,nsamp=nsamp,intercept=intercept,conflev=conflev,
                  random_state=random_state,max_iter=max_iter,tol=tol,bestr=bestr)
    if efficiency_constant(eff)<initial.c:raise ValueError("MM cutoff below S cutoff; increase eff")
    out=MMregcore(y,X,initial.beta,initial.scale,eff=eff,intercept=intercept,
                  conflev=conflev,max_iter=max_iter,tol=tol)
    out.method="MMreg";out.initial=initial
    return out
