"""ASc: normal-model calibration."""
from ._loss_calibration import calibrate, tune

def ASc(c, v=1, *, shapeeff=False):
    """Returns (bdp, eff) as a named tuple; c may be an array. Only location/regression efficiency is implemented; shapeeff=True raises NotImplementedError. Calibration is limited to v=1; higher dimensions raise NotImplementedError."""
    return calibrate(c,v,'AS',shapeeff)
