"""Convert minimum Mahalanobis distances to reference probabilities/scores."""
import numpy as np
from scipy.stats import beta,f,norm
from ._envelopes import inverse_input,scatter_corr


def FSMinvmmd(mmd,v,*,n=None,scaled=False):
    """Map [m,unsquared_distance] to [m,probability,normal_score].

    Inverts FSMenvmmd with the same scaled setting. n defaults to last_m+1;
    supply n for a truncated path. Extreme probabilities can yield infinite
    normal scores.
    """
    n,v,m,distance=inverse_input(mmd,v,n)
    correction=np.ones_like(m) if scaled else scatter_corr(m,n,v)
    statistic=distance**2*correction*m/(m+1)*(m-v)/(v*(m-1))
    q=f.cdf(statistic,v,m-v);prob=beta.cdf(q,m+1,n-m)
    normal=np.where(prob<=.5,norm.ppf(prob),norm.isf(beta.sf(q,m+1,n-m)))
    return np.column_stack((m,prob,normal))
