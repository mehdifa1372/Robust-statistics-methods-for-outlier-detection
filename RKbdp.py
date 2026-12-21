"""Calibrate Rocke loss constants for a breakdown point and rejection rate."""

from ._rocke_calibration import rocke_bdp


def RKbdp(bdp, v, ARP=0.05):
    """Return ``(c, M)`` for Rocke rho at breakdown point ``bdp``.

    ``v`` is the residual dimension and ``ARP`` is the asymptotic rejection
    probability under the reference normal model. The constants use the
    Rocke radial rho function and are found by numerical chi-distribution
    integration.
    """
    return rocke_bdp(bdp, v, ARP)
