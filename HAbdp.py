"""HAbdp: normal-model calibration."""
from ._loss_calibration import calibrate, tune

def HAbdp(bdp, v=1, *, shapeeff=False, abc=(2.,4.,8.)):
    """Returns one scalar tuning constant using bracketed root finding. Only location/regression efficiency is implemented; shapeeff=True raises NotImplementedError. Calibration is limited to v=1; higher dimensions raise NotImplementedError. Hampel breakpoints default to [2,4,8] times the tuning constant."""
    return tune(bdp,v,'HA','bdp',shapeeff,abc)
