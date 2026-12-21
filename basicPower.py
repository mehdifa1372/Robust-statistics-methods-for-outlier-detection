"""Basic power/log transformation."""
from ._transforms import transform

def basicPower(Y,ColtoTra,la,*,inverse=False):
    """Apply y**lambda, or log(y) for lambda=0, to zero-based columns.

    None selects all columns. Positive data required except for lambda=1.
    inverse=True reverses the transform; no Jacobian normalization.
    """
    return transform(Y,ColtoTra,la,'BP',False,inverse)
