"""Tukey M-scale of residuals."""
from ._univariate import vector,configuration
from ._rho import m_scale


def Mscale(u,psifunc=None):
    """Solve mean(rho(u/s,c))=kc1; u is not centered automatically.

    Returns a float. Default Tukey bisquare targets breakdown .5 under a normal
    model. psifunc may be {'class':'TB','c1':c,'kc1':kc}. A bracketed root
    replaces FSDA's iterative scale update, so no initial scale is needed.
    Returns zero for an exact-fit degeneracy. Other rho families are rejected.
    """
    u=vector(u,"u")
    _,c,kc=configuration(psifunc,scale=True)
    return float(m_scale(u,c,kc/(c*c/6)))
