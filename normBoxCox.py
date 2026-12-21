"""normBoxCox: power transformation with optional Jacobian normalization."""
from ._transforms import transform

def normBoxCox(Y,ColtoTra,la,*,Jacobian=True,inverse=False,bsb=None,scale_factors=None,return_factors=False):
    """Transform selected ZERO-BASED columns; None selects all columns.

    la is one value per column (two per column for normYJpn). A scalar la
    broadcasts for the single-parameter transforms. return_factors=True returns
    (transformed, multiplicative_factors). Pass these as scale_factors for a
    normalized inverse. Unlike upstream, an inverse never silently ignores
    Jacobian normalization. bsb selects rows used to estimate that normalization.
    Inputs must be finite; Box-Cox requires strictly positive data. No tables.
    """
    return transform(Y,ColtoTra,la,'BC',Jacobian,inverse,bsb,scale_factors,return_factors)
