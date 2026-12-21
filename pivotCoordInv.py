"""Inverse compositional pivot logratio coordinates."""
import numpy as np
from scipy.special import softmax
from ._composition import basis,matrix,ordering


def pivotCoordInv(Xilr,*,norm=True,pivotvar=0):
    """Return positive unit-sum compositions from D-1 ordinary pivot coordinates.

    Match norm and zero-based pivotvar to the forward call. The nonnormalized
    branch uses the algebraic inverse basis, correcting upstream sign/factor
    inconsistencies. This is not an inverse of the two symmetric coordinates.
    """
    Xilr=matrix(Xilr,1);d=Xilr.shape[1]+1;order=ordering(d,pivotvar)
    B=basis(d,norm);logs=Xilr@np.linalg.pinv(B.T)
    ordered=softmax(logs,axis=1);out=np.empty_like(ordered);out[:,order]=ordered
    return out
