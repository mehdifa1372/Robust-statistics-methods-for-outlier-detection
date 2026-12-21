"""Calibrate Rocke loss constants for a requested efficiency."""

from ._rocke_calibration import rocke_efficiency


def RKeff(eff, v, ARP=0.05):
    """Return ``(c, M)`` for Rocke rho at the requested efficiency.

    ``v`` is the residual dimension and ``ARP`` is the asymptotic rejection
    probability under the reference normal model. The constants use numerical
    chi-distribution integration.
    """
    return rocke_efficiency(eff, v, ARP)
