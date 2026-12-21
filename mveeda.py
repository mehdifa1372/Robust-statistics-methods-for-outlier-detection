"""Raw/reweighted resampling-MVE sensitivity across breakdown points."""
from .mve import mve
from ._common import multivariate_data,RawReweighted
from ._sweeps import grid,common_subsets,scatter_sweep


def mveeda(Y,*,bdp=(.5,.4,.3,.2,.1),nsamp=300,conflev=.975,random_state=None):
    """Return raw/reweighted sweeps from the pilot MVE approximation.

    Shared p+1-point starts preserve bdp order. Cov is (p,p,grid), and MAL is
    squared distances (n,grid). No optional FSDA refinement or GUI.
    """
    Y=multivariate_data(Y);values=grid(bdp,"bdp");n,p=Y.shape
    samples=common_subsets(n,p+1,nsamp,random_state)
    fits=[mve(Y,bdp=b,nsamp=samples,conflev=conflev) for b in values]
    return RawReweighted(scatter_sweep("mveeda-raw","bdp",values,[f.raw for f in fits],n),
                         scatter_sweep("mveeda-reweighted","bdp",values,[f.reweighted for f in fits],n))
