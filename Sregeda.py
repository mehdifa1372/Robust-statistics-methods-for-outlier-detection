"""Sensitivity of Tukey S regression to breakdown point."""
from .Sreg import Sreg
from ._common import regression_data
from ._sweeps import grid,common_subsets,regression_sweep


def Sregeda(y,X,*,bdp=(.5,.4,.3,.2,.1),nsamp=300,intercept=True,conflev=.975,
            random_state=None,max_iter=100,tol=1e-7,bestr=5):
    """Use common elementary subsets for every bdp, preserving grid order.

    Beta rows are [bdp, coefficients...]; RES, Weights and boolean Outliers
    have shape (n,grid_size). No FSDA tStat/covrob modes or GUI. Uses the pilot
    Sreg implementation, so its option/numerical limitations still apply.
    """
    y,X=regression_data(y,X,intercept);values=grid(bdp,"bdp")
    samples=common_subsets(len(y),X.shape[1],nsamp,random_state)
    fits=[Sreg(y,X,bdp=b,nsamp=samples,intercept=False,conflev=conflev,max_iter=max_iter,tol=tol,bestr=bestr) for b in values]
    return regression_sweep("Sregeda","bdp",values,fits,len(y))
