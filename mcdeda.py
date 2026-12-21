"""Raw/reweighted MCD sensitivity across breakdown points."""
from .mcd import mcd
from ._common import multivariate_data,RawReweighted
from ._sweeps import grid,common_subsets,scatter_sweep


def mcdeda(Y,*,bdp=(.5,.4,.3,.2,.1),nsamp=300,conflev=.975,random_state=None,
           max_iter=100,tol=1e-7,bestr=5,smallsamplecor=True):
    """Return raw/reweighted sweeps, using common starting subsets.

    Loc is (grid,p), Cov is (p,p,grid), MAL/Outliers are (n,grid). Raw h records
    actual retained sizes. Supports only the core pilot's normal-model options,
    not modelT, restricted covariance or alternate FSDA thresholds.
    """
    Y=multivariate_data(Y);values=grid(bdp,"bdp");n,p=Y.shape
    samples=common_subsets(n,p+1,nsamp,random_state)
    fits=[mcd(Y,bdp=b,nsamp=samples,conflev=conflev,max_iter=max_iter,tol=tol,
               bestr=bestr,smallsamplecor=smallsamplecor) for b in values]
    return RawReweighted(scatter_sweep("mcdeda-raw","bdp",values,[f.raw for f in fits],n),
                         scatter_sweep("mcdeda-reweighted","bdp",values,[f.reweighted for f in fits],n))
