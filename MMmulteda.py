"""Multivariate MM efficiency sweep with one shared S initialization."""
from .Smult import Smult
from .MMmultcore import MMmultcore
from ._common import multivariate_data
from ._rho import efficiency_constant
from ._sweeps import grid,scatter_sweep


def MMmulteda(Y,*,eff=(.5,.7,.85,.95,.99),bdp=.5,nsamp=300,conflev=.975,
              random_state=None,max_iter=100,tol=1e-7,bestr=5):
    """Return location/scatter paths across LOCATION efficiencies at fixed S scale.

    Cov/Shape have shape (p,p,grid); MAL/Weights/Outliers have (n,grid).
    Only Tukey location efficiency is supported, not effshape. No GUI.
    """
    Y=multivariate_data(Y);values=grid(eff,"eff")
    initial=Smult(Y,bdp=bdp,nsamp=nsamp,conflev=conflev,random_state=random_state,max_iter=max_iter,tol=tol,bestr=bestr)
    if any(efficiency_constant(e,Y.shape[1])<initial.c for e in values):raise ValueError("An MM cutoff is below the S cutoff")
    fits=[MMmultcore(Y,initial.loc,initial.shape,initial.scale,eff=e,conflev=conflev,max_iter=max_iter,tol=tol) for e in values]
    out=scatter_sweep("MMmulteda","eff",values,fits,len(Y));out.initial=initial;out.scale=initial.scale
    return out
