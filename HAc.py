"""HAc: normal-model calibration."""
from ._loss_calibration import calibrate, tune

def HAc(c, v=1, *, shapeeff=False, param=(2.,4.,8.)):
    """Returns (bdp, eff) as a named tuple; c may be an array. Only location/regression efficiency is implemented; shapeeff=True raises NotImplementedError. Calibration is limited to v=1; higher dimensions raise NotImplementedError. Hampel breakpoints default to [2,4,8] times the tuning constant."""
    return calibrate(c,v,'HA',shapeeff,param)
