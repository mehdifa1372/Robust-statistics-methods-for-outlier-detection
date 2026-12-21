"""CDF of a linear combination of noncentral chi-square variables."""

import warnings

import numpy as np
from scipy.integrate import IntegrationWarning, quad


def ncx2mixtcdf(c, n, lb, nc, *, sigma=0.0, lim=10000, tol=1e-8,
                full_output=False):
    """Evaluate the CDF of ``sum(lb[i] * X[i]) + sigma * Z`` at ``c``.

    Each ``X[i]`` is noncentral chi-square with degrees of freedom ``n[i]``
    and noncentrality ``nc[i]``; ``Z`` is standard normal. Coefficients may
    be positive, negative, or zero. The probability is computed by
    Gil-Pelaez inversion of the characteristic function.

    ``lim`` limits the adaptive integration subdivisions and ``tol`` controls
    its absolute and relative error targets. With ``full_output=True``, return
    ``(probability, diagnostics)`` where diagnostics includes the estimated
    integration error, evaluation count, and convergence status.
    """
    c = float(c)
    n = np.asarray(n, dtype=float).reshape(-1)
    lb = np.asarray(lb, dtype=float).reshape(-1)
    nc = np.asarray(nc, dtype=float).reshape(-1)
    sigma, tol = float(sigma), float(tol)
    if not np.isfinite(c) or not np.isfinite(sigma) or sigma < 0:
        raise ValueError("c must be finite and sigma finite and nonnegative")
    if n.size == 0 or n.shape != lb.shape or n.shape != nc.shape:
        raise ValueError("n, lb, and nc must be nonempty vectors of equal length")
    if (not np.isfinite(n).all() or np.any(n < 0)
            or not np.isfinite(lb).all() or not np.isfinite(nc).all()
            or np.any(nc < 0)):
        raise ValueError("n and nc must be finite and nonnegative; lb must be finite")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")
    if isinstance(lim, (bool, np.bool_)) or int(lim) != lim or lim < 1:
        raise ValueError("lim must be a positive integer")
    lim = int(lim)

    active = lb != 0
    n, lb, nc = n[active], lb[active], nc[active]
    if sigma == 0 and lb.size == 0:
        value = float(c > 0)
        diagnostics = {"error": 0.0, "evaluations": 0, "converged": True}
        return (value, diagnostics) if full_output else value

    mean = float(np.sum(lb * (n + nc)))
    variance = float(sigma * sigma + np.sum(lb * lb * (2 * n + 4 * nc)))
    if variance == 0:
        value = float(c > mean)
        diagnostics = {"error": 0.0, "evaluations": 0, "converged": True}
        return (value, diagnostics) if full_output else value

    # Exact support shortcuts avoid unnecessary oscillatory integration.
    if sigma == 0 and np.all(lb >= 0) and c <= 0:
        value = 0.0
        diagnostics = {"error": 0.0, "evaluations": 0, "converged": True}
        return (value, diagnostics) if full_output else value
    if sigma == 0 and np.all(lb <= 0) and c >= 0:
        value = 1.0
        diagnostics = {"error": 0.0, "evaluations": 0, "converged": True}
        return (value, diagnostics) if full_output else value

    def inversion_integrand(t):
        if t == 0:
            return mean - c
        z = 1j * (t * lb)
        log_cf = (-0.5 * sigma * sigma * t * t
                  - 0.5 * np.sum(n * np.log1p(-2.0 * z))
                  + np.sum(z * nc / (1.0 - 2.0 * z)))
        phase = np.exp(log_cf - 1j * t * c)
        # The limit at zero is E[Q] - c; use it close to zero to avoid loss
        # of precision when the imaginary part is divided by a tiny t.
        if t * np.sqrt(variance) < 1e-5:
            return mean - c
        return float(np.imag(phase) / t)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", IntegrationWarning)
        value_int, error, info, *message = quad(
            inversion_integrand, 0.0, np.inf,
            epsabs=tol, epsrel=tol, limit=lim, full_output=1,
        )
    probability = float(np.clip(0.5 - value_int / np.pi, 0.0, 1.0))
    converged = not message and not any(issubclass(w.category, IntegrationWarning) for w in caught)
    diagnostics = {
        "error": float(error / np.pi),
        "evaluations": int(info.get("neval", 0)),
        "converged": bool(converged),
    }
    if message:
        diagnostics["message"] = str(message[0])
    if caught:
        diagnostics["warning"] = str(caught[0].message)
    if not converged:
        warnings.warn("Mixture chi-square CDF inversion did not meet the requested tolerance",
                      RuntimeWarning, stacklevel=2)
    return (probability, diagnostics) if full_output else probability
