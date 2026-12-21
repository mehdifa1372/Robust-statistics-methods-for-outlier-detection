"""Compute an M estimate of scale from residuals or distances."""

from collections.abc import Mapping

import numpy as np
from scipy.optimize import brentq

from ._loss_families import evaluate


_FAMILY_ALIASES = {
    "bisquare": "TB",
    "tukey": "TB",
    "optimal": "OPT",
    "hyperbolic": "HYP",
    "hampel": "HA",
}


def Mscale1(u, psifunc, initialsc=None, tol=1e-7, maxiter=1200):
    """Return the scale solving ``mean(rho(u / scale)) = psifunc['kc1']``.

    ``psifunc`` is a mapping with ``class``, ``c1`` and ``kc1`` entries.
    Supported classes are TB (bisquare), OPT (optimal), HYP (hyperbolic),
    and HA (Hampel), including their descriptive names. ``initialsc`` may be
    supplied as a positive starting scale; the solution is found with a
    bracketed root solver. ``tol`` and ``maxiter`` control the root solver.
    The returned value is a nonnegative scalar.
    """
    values = np.asarray(u, dtype=float)
    if values.size == 0 or values.ndim > 2 or not np.isfinite(values).all():
        raise ValueError("u must be a nonempty finite vector")
    values = values.reshape(-1)
    if not isinstance(psifunc, Mapping):
        raise TypeError("psifunc must be a mapping")
    try:
        family_key = str(psifunc["class"])
        tuning = psifunc["c1"]
        target = float(psifunc["kc1"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("psifunc must contain class, c1 and kc1") from exc
    family = _FAMILY_ALIASES.get(family_key.lower(), family_key.upper())
    if family not in {"TB", "OPT", "HYP", "HA"}:
        raise ValueError("class must be TB, OPT, HYP, or HA")
    tuning_array = np.asarray(tuning, dtype=float)
    if tuning_array.size == 0 or not np.isfinite(tuning_array).all():
        raise ValueError("c1 must contain finite tuning values")
    if not np.isfinite(target) or target <= 0:
        raise ValueError("kc1 must be finite and positive")
    tol = float(tol)
    maxiter = int(maxiter)
    if not np.isfinite(tol) or tol <= 0 or maxiter < 1:
        raise ValueError("tol and maxiter must be positive")
    if initialsc is not None:
        initialsc = float(initialsc)
        if not np.isfinite(initialsc) or initialsc <= 0:
            raise ValueError("initialsc must be finite and positive")

    peak = float(np.max(np.abs(values)))
    if peak == 0:
        return 0.0

    def rho_mean(scale):
        if family == "HA":
            return float(np.mean(evaluate(values / scale, tuning, family, "rho")))
        if family == "HYP":
            return float(np.mean(evaluate(values / scale, tuning, family, "rho")))
        c = float(tuning_array.reshape(-1)[0])
        return float(np.mean(evaluate(values / scale, c, family, "rho")))

    # Use a scale near the data magnitude, adjusted by an optional initializer.
    upper = initialsc if initialsc is not None else peak
    upper = max(upper, np.finfo(float).tiny)
    f_upper = rho_mean(upper) - target
    if f_upper > 0:
        for _ in range(maxiter):
            upper *= 2
            f_upper = rho_mean(upper) - target
            if f_upper <= 0:
                break
        else:
            raise RuntimeError("M-scale root could not be bracketed above")
        lower = upper / 2
    else:
        lower = upper / 2
        for _ in range(maxiter):
            if rho_mean(lower) - target > 0:
                break
            upper, lower = lower, lower / 2
        else:
            return 0.0

    try:
        return float(brentq(lambda s: rho_mean(s) - target, lower, upper,
                            xtol=max(np.finfo(float).tiny, tol * peak),
                            rtol=max(4 * np.finfo(float).eps, tol),
                            maxiter=maxiter))
    except ValueError as exc:
        raise ValueError("kc1 is outside the attainable range for this rho function") from exc
