"""Theoretical minimum-deletion-residual Forward Search envelopes."""
import numpy as np
from scipy.stats import beta,t
from ._envelopes import envelope_grid,regression_corr


def FSRenvmdr(n,p,*,init=None,prob=(.01,.5,.99)):
    """Return columns [m, envelope(prob[0]), ...], with m from init to n-1.

    p counts all regression coefficients INCLUDING the intercept. Uses FSDA's
    order-statistic/Student-t formula and normal truncation correction. These
    are pointwise model-based envelopes, not simultaneous error guarantees.
    """
    default=lambda n,p:p+1 if n<40 else min(3*p+1,(n+p+1)//2)
    n,p,m,prob=envelope_grid(n,p,init,prob,default)
    q=beta.ppf(prob[None,:],m[:,None]+1,n-m[:,None])
    values=t.ppf((1+q)/2,m[:,None]-p)/np.sqrt(regression_corr(m,n))[:,None]
    return np.column_stack((m,values))
