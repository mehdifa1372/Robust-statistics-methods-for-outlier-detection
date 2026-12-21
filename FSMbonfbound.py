"""FSDA Bonferroni-style multivariate Forward Search bounds."""
import numpy as np
from scipy.stats import f,chi2
from ._envelopes import envelope_grid


def FSMbonfbound(n,p,*,init=None,prob=(.01,.5,.99),distrib="F"):
    """Return [m,bounds...] in unsquared distance units, using F or chi2.

    Implements the upstream n/(n-1) and subset-degree-of-freedom factors.
    This produces reference bounds only, not an automatic detection decision.
    """
    n,p,m,prob=envelope_grid(n,p,init,prob,lambda n,p:(n+p+1)//2+1)
    tail=(1-prob[None,:])/(m[:,None]+1)
    if distrib=="chi2":values=np.sqrt(chi2.isf(tail,p))
    elif distrib=="F":values=np.sqrt(n/(n-1)*p*(m[:,None]-1)/(m[:,None]-p)*f.isf(tail,p,m[:,None]-p))
    else:raise ValueError("distrib must be 'F' or 'chi2'")
    return np.column_stack((m,values))
