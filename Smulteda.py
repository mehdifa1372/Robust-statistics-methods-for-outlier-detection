"""Multivariate S sensitivity to breakdown point using shared subsets."""
from .Smult import Smult
from ._common import multivariate_data
from ._sweeps import grid,common_subsets,scatter_sweep


def Smulteda(Y,*,bdp=(.5,.4,.3,.2,.1),nsamp=300,conflev=.975,random_state=None,max_iter=100,tol=1e-7,bestr=5):
    """Return Loc (grid,p), Cov/Shape (p,p,grid), MAL/Weights/Outliers (n,grid).

    Scale has one entry per bdp; MAL contains squared distances. Input grid
    order is retained. Only the pilot Tukey S estimator is used; no GUI.
    """
    Y=multivariate_data(Y);values=grid(bdp,"bdp");n,p=Y.shape
    samples=common_subsets(n,p+1,nsamp,random_state)
    fits=[Smult(Y,bdp=b,nsamp=samples,conflev=conflev,max_iter=max_iter,tol=tol,bestr=bestr) for b in values]
    return scatter_sweep("Smulteda","bdp",values,fits,n)
