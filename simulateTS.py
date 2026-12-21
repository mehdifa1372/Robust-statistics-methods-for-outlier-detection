"""Simulate time series with polynomial trend and seasonal components."""

import numpy as np

from ._common import Result, integer


def _ar_coefficients(model):
    raw_lags = model.get("ARp", None)
    if raw_lags is None or not np.size(raw_lags):
        if model.get("ARb", None) is not None and np.size(model.get("ARb")):
            raise ValueError("model.ARb cannot be supplied without model.ARp")
        return np.empty(0, dtype=int), np.empty(0, dtype=float)
    lags = np.asarray(raw_lags, dtype=float).reshape(-1)
    if (not np.isfinite(lags).all() or np.any(lags < 0)
            or np.any(lags != np.floor(lags))):
        raise ValueError("model.ARp must contain nonnegative integer lags")
    coefficients = model.get("ARb", None)
    if coefficients is None or not np.size(coefficients):
        return np.empty(0, dtype=int), np.empty(0, dtype=float)
    coefficients = np.asarray(coefficients, dtype=float).reshape(-1)
    lags = lags.astype(int)
    if coefficients.size != lags.size or not np.isfinite(coefficients).all():
        raise ValueError("model.ARb must contain one finite coefficient per entry in model.ARp")
    positive = lags > 0
    lags, coefficients = lags[positive], coefficients[positive]
    if np.unique(lags).size != lags.size:
        raise ValueError("model.ARp must not repeat positive lags")
    return lags, coefficients


def _ar_filter(values, lags, coefficients):
    """Apply a causal sparse AR filter along the first array axis."""
    values = np.asarray(values, dtype=float)
    filtered = values.copy()
    for row in range(values.shape[0]):
        for lag, coefficient in zip(lags, coefficients):
            if row >= lag:
                filtered[row] += coefficient * filtered[row - lag]
    return filtered


def _ar_variance_factor(lags, coefficients):
    """Approximate stationary variance inflation for filtered innovations."""
    if not lags.size:
        return 1.0
    length = max(2000, 100 * int(np.max(lags)))
    length = min(length, 20000)
    impulse = np.zeros(length)
    impulse[0] = 1.0
    for index in range(length):
        for lag, coefficient in zip(lags, coefficients):
            if index >= lag:
                impulse[index] += coefficient * impulse[index - lag]
    factor = float(impulse @ impulse)
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("model.ARp and model.ARb produce a non-finite error process")
    return factor


def simulateTS(T, *, model=None, random_state=None):
    """Generate time series from trend, seasonality, covariates and a level shift.

    ``model`` is a mapping of model fields. Trend orders 0--3 use coefficients
    in intercept-first order. ``seasonal`` gives the number of harmonics; a
    value above 100 encodes the harmonic count in the last two digits and the
    time-varying amplitude order in the hundreds. Covariates may be supplied
    as a matrix in ``X`` or requested as a count of standard-normal columns.
    The result contains ``y``, each signal component, the irregular component,
    the AR contribution, innovations, and normalized model fields. Sparse AR
    terms in the response or irregular component are controlled by ``ARp``,
    ``ARb``, and ``ARIMAX``. Plotting, date labels, and file output are omitted.
    """
    T = integer(T, "T")
    model = {} if model is None else dict(model)
    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    t = np.arange(1, T + 1, dtype=float)

    trend = np.zeros(T)
    order = model.get("trend", 1)
    trend_empty = (order is None or (isinstance(order, str) and not order.strip())
                   or np.size(order) == 0)
    if not trend_empty:
        order = integer(order, "model.trend", minimum=0)
        if order > 3:
            raise ValueError("model.trend must be between 0 and 3")
        if order:
            coefficients = np.asarray(model.get("trendb", [0.0, 1.0]), dtype=float).reshape(-1)
            if coefficients.size != order + 1 or not np.isfinite(coefficients).all():
                raise ValueError("model.trendb must have trend + 1 finite coefficients")
            trend = sum(coefficients[j] * t**j for j in range(order + 1))
    else:
        model["trend"] = None

    seasonal = np.zeros(T)
    seasonal_spec = model.get("seasonal", None)
    seasonal_empty = (seasonal_spec is None or
                      (isinstance(seasonal_spec, str) and not seasonal_spec.strip()) or
                      np.size(seasonal_spec) == 0)
    if not seasonal_empty and float(seasonal_spec) != 0:
        seasonal_spec = integer(seasonal_spec, "model.seasonal", minimum=1)
        growth_order, harmonics = divmod(seasonal_spec, 100) if seasonal_spec > 100 else (0, seasonal_spec)
        if harmonics == 0 or growth_order > 3:
            raise ValueError("model.seasonal must encode 1–99 harmonics and at most cubic amplitude")
        period = float(model.get("s", 12))
        if not np.isfinite(period) or period <= 0:
            raise ValueError("model.s must be finite and positive")
        harmonic_terms = []
        for j in range(1, harmonics + 1):
            harmonic_terms.extend((np.cos(2 * np.pi * j * t / period),
                                   np.sin(2 * np.pi * j * t / period)))
        if period.is_integer() and int(period) % 2 == 0 and harmonics >= int(period) // 2:
            harmonic_terms.pop()  # Nyquist sine term is identically zero.
        coefficients = np.asarray(model.get("seasonalb", []), dtype=float).reshape(-1)
        if coefficients.size != len(harmonic_terms) + growth_order or not np.isfinite(coefficients).all():
            raise ValueError("model.seasonalb must match the harmonic and amplitude terms")
        base = sum(coefficients[j] * harmonic_terms[j] for j in range(len(harmonic_terms)))
        amplitude = 1.0 + sum(coefficients[len(harmonic_terms) + j] * t**(j + 1)
                              for j in range(growth_order))
        seasonal = base * amplitude
    else:
        model["seasonal"] = None

    Xspec = model.get("X", None)
    x_empty = (Xspec is None or (isinstance(Xspec, str) and not Xspec.strip())
               or np.size(Xspec) == 0)
    if x_empty:
        predictors = np.empty((T, 0))
    elif np.isscalar(Xspec):
        count = integer(Xspec, "model.X")
        predictors = rng.standard_normal((T, count))
    else:
        predictors = np.asarray(Xspec, dtype=float)
        if predictors.ndim == 1:
            predictors = predictors[:, None]
        if predictors.ndim != 2 or predictors.shape[0] != T or not np.isfinite(predictors).all():
            raise ValueError("model.X must be a finite T-by-p matrix")
    Xb = np.asarray(model.get("Xb", np.ones(predictors.shape[1])), dtype=float).reshape(-1)
    if Xb.size != predictors.shape[1] or not np.isfinite(Xb).all():
        raise ValueError("model.Xb must have one finite coefficient per covariate")
    x_component = predictors @ Xb

    level_shift = np.zeros(T)
    shift_at = model.get("lshift", None)
    if shift_at is not None and np.size(shift_at):
        if not np.isscalar(shift_at):
            raise ValueError("model.lshift must be a single one-based position")
        positions = np.array([integer(shift_at, "model.lshift")])
        if np.any(positions < 1) or np.any(positions > T):
            raise ValueError("model.lshift positions must be between 1 and T")
        magnitude = float(model.get("lshiftb", 1.0))
        if not np.isfinite(magnitude):
            raise ValueError("model.lshiftb must be finite")
        level_shift[np.min(positions) - 1:] = magnitude
    else:
        model["lshift"] = None

    signal = trend + seasonal + x_component + level_shift
    nsim = integer(model.get("nsim", 1), "model.nsim")
    lags, ar_coefficients = _ar_coefficients(model)
    arimax = model.get("ARIMAX", False)
    if not isinstance(arimax, (bool, np.bool_)):
        raise ValueError("model.ARIMAX must be boolean")
    variance_factor = _ar_variance_factor(lags, ar_coefficients)
    residuals = model.get("residuals", None)
    if residuals is not None and np.size(residuals):
        innovations = np.asarray(residuals, dtype=float)
        if innovations.ndim == 1:
            innovations = innovations[:, None]
        if innovations.shape != (T, nsim) or not np.isfinite(innovations).all():
            raise ValueError("model.residuals must have shape (T, nsim) and finite values")
    elif model.get("sigmaeps", None) is not None and np.size(model.get("sigmaeps")):
        sigma = float(model["sigmaeps"])
        if not np.isfinite(sigma) or sigma < 0:
            raise ValueError("model.sigmaeps must be finite and nonnegative")
        innovations = rng.normal(0.0, sigma, size=(T, nsim))
    else:
        ratio = float(model.get("signal2noiseratio", 1.0))
        if not np.isfinite(ratio) or ratio <= 0:
            raise ValueError("model.signal2noiseratio must be finite and positive")
        signal_variance = float(np.var(signal))
        target_noise_variance = signal_variance / ratio
        if arimax and lags.size:
            deterministic_ar = _ar_filter(signal[:, None], lags, ar_coefficients)[:, 0] - signal
            target_noise_variance -= float(np.var(deterministic_ar))
        sigma = (np.sqrt(max(target_noise_variance, 0.0) / variance_factor)
                 if signal_variance > 0 else 1.0)
        innovations = rng.normal(0.0, sigma, size=(T, nsim))

    if lags.size and arimax:
        response = _ar_filter(signal[:, None] + innovations, lags, ar_coefficients)
        ar_component = response - signal[:, None] - innovations
        irregular = response - signal[:, None]
    elif lags.size:
        irregular = _ar_filter(innovations, lags, ar_coefficients)
        ar_component = np.zeros_like(irregular)
        response = signal[:, None] + irregular
    else:
        irregular = innovations
        ar_component = np.zeros_like(irregular)
        response = signal[:, None] + irregular

    model.setdefault("s", 12)
    model["nsim"] = nsim
    model["X"] = predictors
    model["ARp"] = lags.copy()
    model["ARb"] = ar_coefficients.copy()
    model["ARIMAX"] = bool(arimax)
    return Result(y=response, signal=signal, trend=trend, seasonal=seasonal,
                  X=x_component, Xdesign=predictors, lshift=level_shift,
                  XAR=ar_component, irregular=irregular,
                  innovations=innovations, model=model)
