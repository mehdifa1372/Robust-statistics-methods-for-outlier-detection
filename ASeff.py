"""ASeff: normal-model calibration."""
from ._loss_calibration import calibrate, tune

def ASeff(eff, v=1, *, shapeeff=False):
    """Returns one scalar tuning constant using bracketed root finding. Only location/regression efficiency is implemented; shapeeff=True raises NotImplementedError. Calibration is limited to v=1; higher dimensions raise NotImplementedError."""
    return tune(eff,v,'AS','eff',shapeeff)
