"""Estimate spot leverage with Fourier-Malliavin coefficients."""
import numpy as np

from ._fourier_higher_spot import evaluate, prepare, shifted


def FM_spot_lev(x, t, T, *, N=None, M=None, L=None, tau=None):
    """Compute the spot leverage path and its evaluation grid."""
    (_, horizon, frequency, bandwidth, outer, evaluation_times,
     cr, local_m, _) = prepare(x, t, T, N, M, L, tau=tau)
    frequencies_m = np.arange(-bandwidth, bandwidth + 1)
    derivative = (2j * np.pi / horizon) * frequencies_m * local_m
    center = frequency + bandwidth + outer
    frequencies_l = np.arange(-outer, outer + 1)
    leverage = np.empty(2 * outer + 1, dtype=complex)
    for i, shift in enumerate(frequencies_l):
        shifted_coefficients = shifted(cr, center, frequencies_m, shift)
        leverage[i] = horizon / (2 * bandwidth + 1) * np.sum(
            derivative * shifted_coefficients[::-1]
        )
    spot = evaluate(leverage, frequencies_l, evaluation_times, horizon, outer + 1)
    return spot, evaluation_times
