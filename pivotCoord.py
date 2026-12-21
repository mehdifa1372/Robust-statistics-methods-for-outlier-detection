"""Compositional pivot logratio coordinates."""
import numpy as np
from ._composition import basis,matrix,ordering


def pivotCoord(X,*,sympivotcoord=False,pivotvar=0,norm=True):
    """Map positive rows to D-1 logratios; norm=True gives orthonormal ILR.

    pivotvar is ZERO-BASED. sympivotcoord=True returns the upstream two
    symmetric coordinates of columns 0/1 (requires D>=3, ignores pivotvar).
    Zero components are rejected. Products are evaluated in log space.
    """
    X=matrix(X,2)
    if np.any(X<=0):raise ValueError('Compositions must be strictly positive')
    d=X.shape[1];logs=np.log(X)
    if sympivotcoord:
        if d<3:raise ValueError('Symmetric coordinates require at least 3 components')
        h=d-1+np.sqrt(d*(d-2));p1=np.sqrt(h/(2*d));p3=(np.sqrt(d-2)+np.sqrt(d))/(np.sqrt(d-2)*h);p4=1/h
        tail=p3*logs[:,2:].sum(axis=1)
        return p1*np.column_stack((logs[:,0]-p4*logs[:,1]-tail,logs[:,1]-p4*logs[:,0]-tail))
    return logs[:,ordering(d,pivotvar)]@basis(d,norm).T
