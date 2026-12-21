"""Dispatch columnwise Box-Cox, Yeo-Johnson, or basic-power transformations."""
import numpy as np
from ._transforms import transform


def Powertra(Y,la,*,ColtoTra=None,Jacobian=True,family='BoxCox',inverse=False,
             standardize=False,scale_factors=None,return_factors=False):
    """Select a power family, optionally standardizing all output columns.

    Column indices are zero-based. Normalized inverse calls need scale_factors
    returned by the forward call. Standardization uses sample SD (ddof=1);
    constant columns become zero. Inverse with standardize=True is rejected:
    undo standardization using the original means/SDs first.
    """
    families={'BoxCox':'BC','YeoJohnson':'YJ','YJ':'YJ','basicpower':'BP'}
    if family not in families:raise ValueError('Unknown family: use BoxCox, YeoJohnson, YJ, or basicpower')
    if inverse and standardize:raise ValueError('Undo standardization before requesting an inverse')
    out,factors=transform(Y,ColtoTra,la,families[family],Jacobian and family!='basicpower',inverse,
                          scale_factors=scale_factors,return_factors=True)
    if standardize:
        if len(out)<2:raise ValueError('Standardization requires at least two rows')
        sd=np.std(out,axis=0,ddof=1);out=(out-out.mean(axis=0))/np.where(sd>0,sd,1.)
    return (out,factors) if return_factors else out
