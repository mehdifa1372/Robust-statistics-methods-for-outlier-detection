"""Estimate spot volatility of volatility with Fourier-Malliavin coefficients."""
import numpy as np

from ._fourier_higher_spot import evaluate, prepare, shifted


def FM_spot_volvol(x, t, T, *, N=None, M=None, L=None, tau=None):
    """Compute the spot volatility-of-volatility path and its time grid."""
    (_, horizon, frequency, bandwidth, outer, evaluation_times,
     _, local_m, local_combined) = prepare(
         x, t, T, N, M, L, exponent=0.4, tau=tau
     )
    frequencies_m = np.arange(-bandwidth, bandwidth + 1)
    derivative_m = (2j * np.pi / horizon) * frequencies_m * local_m
    combined = bandwidth + outer
    center = combined
    frequencies_combined = np.arange(-combined, combined + 1)
    derivative_combined = (2j * np.pi / horizon) * frequencies_combined * local_combined
    volvol = np.empty(2 * outer + 1, dtype=complex)
    for i, shift in enumerate(range(-outer, outer + 1)):
        derivative_slice = shifted(derivative_combined, center, frequencies_m, shift)
        volvol[i] = horizon / (2 * bandwidth + 1) * np.sum(
            derivative_m * derivative_slice[::-1]
        )
    frequencies_l = np.arange(-outer, outer + 1)
    spot = evaluate(volvol, frequencies_l, evaluation_times, horizon, outer + 1)
    return spot, evaluation_times
