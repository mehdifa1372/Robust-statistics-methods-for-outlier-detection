"""Rousseeuw-Croux Sn robust scale with the inspected FSDA median convention."""
import numpy as np
from ._univariate import reduce_scale


def Sn(X,axis=0,*,finite_sample=True):
    """Robust scale from pairwise distances; O(n^2) time and O(n) workspace.

    Reproduces FSDA's lower inner order statistic floor((n+1)/2) and upper
    outer order statistic floor(n/2)+1 (one-based formulas), including self
    distances. These conventions matter for even n. No large-n binning.
    axis=0 operates on columns; axis=None flattens the input.
    """
    def core(x):
        n=len(x);inner=(n+1)//2-1;outer=n//2
        medians=np.array([np.partition(np.abs(x-value),inner)[inner] for value in x])
        factors={2:.743,3:1.851,4:.954,5:1.351,6:.993,7:1.198,8:1.005,9:1.131}
        cn=factors.get(n,n/(n-.9) if n%2 else 1.) if finite_sample else 1.
        return float(1.1926*cn*np.partition(medians,outer)[outer])
    return reduce_scale(X,core,axis)
