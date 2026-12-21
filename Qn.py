"""Rousseeuw-Croux Qn robust scale using FSDA's constants."""
import numpy as np
from scipy.spatial.distance import pdist
from ._univariate import reduce_scale
from ._common import integer


def Qn(X,axis=0,*,finite_sample=True,max_pairs=20_000_000):
    """Return Qn scale: corrected 2.2219 times the k-th pairwise distance.

    h=floor(n/2)+1, k=h*(h-1)/2. axis=0 means columns for matrices;
    axis=None pools all entries. Axes are zero-based. Exact pairwise calculation
    uses O(n^2) time and memory; max_pairs limits the allocation size.
    """
    max_pairs=integer(max_pairs,"max_pairs")
    def core(x):
        n=len(x)
        if n*(n-1)//2>max_pairs:
            raise ValueError("Qn pairwise allocation exceeds max_pairs; use smaller data or explicitly increase the limit")
        h=n//2+1;k=h*(h-1)//2
        distances=pdist(x[:,None],metric="cityblock")
        q=np.partition(distances,k-1)[k-1]
        factors={2:.399,3:.994,4:.512,5:.844,6:.611,7:.857,8:.669,9:.872}
        dn=factors.get(n,n/(n+(1.4 if n%2 else 3.8))) if finite_sample else 1.
        return float(2.2219*dn*q)
    return reduce_scale(X,core,axis)
