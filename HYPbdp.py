"""Find hyperbolic loss parameters for a target breakdown point."""
from ._hyp import tune


def HYPbdp(bdp, v=1, *, k=4.5):
    """Return cutoff and auxiliary parameters for target breakdown point."""
    if v != 1:
        raise NotImplementedError("HYP calibration is implemented for v=1")
    return tune(bdp, "bdp", k)
