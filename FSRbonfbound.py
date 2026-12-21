"""FSDA Bonferroni-style regression Forward Search bounds."""
import numpy as np
from scipy.stats import t
from ._envelopes import envelope_grid


def FSRbonfbound(n,p,*,init=None,prob=(.01,.5,.99)):
    """Return [m,bounds...] using abs(t.ppf((1-prob)/(m+1),m-p)).

    p includes the intercept. This follows the upstream bound formula exactly;
    it is distinct from FSRenvmdr and does not implement automatic signaling.
    """
    n,p,m,prob=envelope_grid(n,p,init,prob,lambda n,p:(n+p+1)//2+1)
    values=np.abs(t.ppf((1-prob[None,:])/(m[:,None]+1),m[:,None]-p))
    return np.column_stack((m,values))
