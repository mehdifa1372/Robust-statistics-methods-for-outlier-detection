"""Convert minimum deletion residuals to reference probabilities/normal scores."""
import numpy as np
from scipy.stats import beta,t,norm
from ._envelopes import inverse_input,regression_corr


def FSRinvmdr(mdr,p,*,n=None):
    """Map [m,nonnegative_mdr] to [m,probability,normal_score].

    Uses the inverse of FSRenvmdr; p includes the intercept. n defaults to
    last_m+1, so pass n explicitly for a truncated path. No struct/plot modes.
    Mathematically extreme probabilities can have infinite normal scores.
    """
    n,p,m,distance=inverse_input(mdr,p,n)
    q=2*t.cdf(distance*np.sqrt(regression_corr(m,n)),m-p)-1
    q=np.clip(q,0,1);prob=beta.cdf(q,m+1,n-m)
    normal=np.where(prob<=.5,norm.ppf(prob),norm.isf(beta.sf(q,m+1,n-m)))
    return np.column_stack((m,prob,normal))
