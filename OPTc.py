"""OPTc: normal-model calibration."""
from ._loss_calibration import calibrate, tune

def OPTc(c, v=1, *, shapeeff=False):
    """Returns (bdp, eff) as a named tuple; c may be an array. Only location/regression efficiency is implemented; shapeeff=True raises NotImplementedError."""
    return calibrate(c,v,'OPT',shapeeff)
