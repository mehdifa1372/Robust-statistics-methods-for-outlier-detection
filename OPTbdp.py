"""OPTbdp: normal-model calibration."""
from ._loss_calibration import calibrate, tune

def OPTbdp(bdp, v=1, *, shapeeff=False):
    """Returns one scalar tuning constant using bracketed root finding. Only location/regression efficiency is implemented; shapeeff=True raises NotImplementedError."""
    return tune(bdp,v,'OPT','bdp',shapeeff)
