"""Adjusted Rand, Rand, Mirkin and Hubert partition agreement indices."""
from typing import NamedTuple
import numpy as np
from ._partitions import contingency


class RandIndices(NamedTuple):
    AR:float
    RI:float
    MI:float
    HI:float


def RandIndexFS(c1,c2=None,noisecluster=None):
    """Return (AR, RI, MI, HI) from two partitions or a contingency table.

    Pass noisecluster=-1 to omit rows trimmed by either clustering result.
    Following FSDA, AR is defined as 0 when its adjustment denominator is zero
    (some other libraries instead use 1 for identical degenerate partitions).
    """
    table=contingency(c1,c2,noisecluster);n=table.sum();total=n*(n-1)/2
    pairs=lambda x:np.sum(x*(x-1)/2)
    both=pairs(table);rows=pairs(table.sum(axis=1));cols=pairs(table.sum(axis=0))
    expected=rows*cols/total;denominator=.5*(rows+cols)-expected
    adjusted=(both-expected)/denominator if denominator!=0 else 0.
    agree=total-rows-cols+2*both;ri=agree/total
    return RandIndices(float(adjusted),float(ri),float(1-ri),float(2*ri-1))
