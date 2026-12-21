"""Fowlkes-Mallows agreement, adjustment, expectation and null variance."""
from typing import NamedTuple
import numpy as np
from ._partitions import contingency


class FowlkesMallowsIndices(NamedTuple):
    ABk:float
    Bk:float
    EBk:float
    VarBk:float


def FowlkesMallowsIndex(c1,c2=None,noisecluster=None):
    """Return (adjusted index, index, null expectation, null variance).

    The sample size is computed as the sum of table counts. noisecluster=-1 drops rows
    trimmed by either partition. Undefined denominators produce NaN explicitly;
    the supplied asymptotic variance formula requires n>=4.
    """
    M=contingency(c1,c2,noisecluster);n=M.sum();a=M.sum(axis=1);b=M.sum(axis=0)
    T=np.sum(M*M)-n;P=np.sum(a*a)-n;Q=np.sum(b*b)-n
    if P*Q==0:return FowlkesMallowsIndices(np.nan,np.nan,0.,np.nan)
    root=np.sqrt(P*Q);B=T/root;E=root/(n*(n-1))
    adjusted=(B-E)/(1-E) if E!=1 else np.nan
    variance=np.nan
    if n>=4:
        P2=np.sum(a*(a-1)*(a-2));Q2=np.sum(b*(b-1)*(b-2))
        variance=(2/(n*(n-1))+4*P2*Q2/(n*(n-1)*(n-2)*P*Q)
                  +(P-2-4*P2/P)*(Q-2-4*Q2/Q)/(n*(n-1)*(n-2)*(n-3))
                  -P*Q/(n*n*(n-1)**2))
        if -1e-12<variance<0:variance=0.
    return FowlkesMallowsIndices(float(adjusted),float(B),float(E),float(variance))
