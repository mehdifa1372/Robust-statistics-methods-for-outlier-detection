"""Theoretical minimum-Mahalanobis-distance Forward Search envelopes."""
import numpy as np
from scipy.stats import beta,f
from ._envelopes import envelope_grid,scatter_corr


def FSMenvmmd(n,v,*,init=None,prob=(.01,.5,.99),scaled=False):
    """Return [m, envelope columns] in UNSQUARED distance units.

    v is the data dimension. scaled=False includes FSDA's normal truncation
    correction; scaled=True omits it, for already-consistency-scaled distances.
    Pointwise theoretical reference, not a familywise outlier test.
    """
    n,v,m,prob=envelope_grid(n,v,init,prob,lambda n,p:max(p+1,int(.6*n)))
    q=beta.ppf(prob[None,:],m[:,None]+1,n-m[:,None])
    multiplier=v*(m+1)/m*(m-1)/(m-v)
    correction=np.ones_like(m) if scaled else scatter_corr(m,n,v)
    values=np.sqrt(multiplier[:,None]*f.ppf(q,v,m[:,None]-v)/correction[:,None])
    return np.column_stack((m,values))
