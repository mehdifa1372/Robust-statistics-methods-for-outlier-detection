"""Estimate spot quarticity with Fourier-Malliavin coefficients."""
import numpy as np

from ._fourier_higher_spot import evaluate, prepare, shifted


def FM_spot_quart(x, t, T, *, N=None, M=None, L=None, tau=None):
    """Compute the spot quarticity path and its evaluation grid."""
    (_, horizon, frequency, bandwidth, outer, evaluation_times,
     _, local_m, local_combined) = prepare(x, t, T, N, M, L, tau=tau)
    frequencies_m = np.arange(-bandwidth, bandwidth + 1)
    combined = bandwidth + outer
    center = combined
    frequencies_combined = np.arange(-combined, combined + 1)
    quarticity = np.empty(2 * outer + 1, dtype=complex)
    for i, shift in enumerate(range(-outer, outer + 1)):
        local_slice = shifted(local_combined, center, frequencies_m, shift)
        quarticity[i] = horizon * np.sum(local_m * local_slice[::-1])
    frequencies_l = np.arange(-outer, outer + 1)
    spot = evaluate(quarticity, frequencies_l, evaluation_times, horizon, outer)
    return spot, evaluation_times
