"""Robustly fit trend and seasonal models to a time series."""

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import t as student_t

from ._common import Result, integer
from .LXS import LXS, _cutoff


def _fit_time_varying_seasonality(response, model, growth_order, harmonics,
                                 h, bdp, nsamp, conflev, random_state,
                                 max_iter, tol, rew):
    """Fit a polynomially varying seasonal amplitude with trimmed least squares."""
    if harmonics < 1 or growth_order > 3:
        raise ValueError("time-varying model.seasonal must encode 1–99 harmonics and up to cubic amplitude")
    period = float(model.get("s", 12))
    if not np.isfinite(period) or period <= 0 or harmonics > int(np.floor(period / 2)):
        raise ValueError("model.s and model.seasonal do not define a valid seasonality")

    base_model = dict(model)
    base_model["seasonal"] = harmonics
    shift_spec = model.get("lshift", 0)
    if shift_spec is None or not np.size(shift_spec) or (np.isscalar(shift_spec) and float(shift_spec) == 0):
        candidates = [None]
    elif np.isscalar(shift_spec) and float(shift_spec) == -1:
        base, _, _ = _model_design(response, base_model)
        p_base = base.shape[1] + growth_order
        candidates = list(range(p_base + 1, response.size - p_base + 1))
    else:
        raw = np.asarray(shift_spec, dtype=float).reshape(-1)
        if not np.isfinite(raw).all() or np.any(raw < 1) or np.any(raw > response.size) or np.any(raw != np.floor(raw)):
            raise ValueError("model.lshift must contain valid one-based positions, 0, or -1")
        candidates = list(dict.fromkeys(raw.astype(int).tolist()))
    if not candidates:
        raise ValueError("the series is too short to search for a level shift")

    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    t = np.arange(1, response.size + 1, dtype=float)
    fits = []
    for position in candidates:
        design, valid, base_names = _model_design(response, base_model, lshift=position)
        harmonic_indices = np.array([i for i, name in enumerate(base_names)
                                     if name.startswith(("cos", "sin"))], dtype=int)
        if len(harmonic_indices) == 0:
            continue
        insertion = int(harmonic_indices[-1] + 1)
        names = list(base_names)
        growth_names = [f"varam{degree}" for degree in range(1, growth_order + 1)]
        names[insertion:insertion] = growth_names
        growth_indices = np.arange(insertion, insertion + growth_order)
        base_to_output = np.array([i if i < insertion else i + growth_order
                                   for i in range(len(base_names))], dtype=int)
        if valid.size <= len(names):
            continue
        initial = LXS(response[valid], design[valid], lms=2, h=h, bdp=bdp,
                      nsamp=nsamp, intercept=False, rew=False, conflev=conflev,
                      random_state=rng, max_iter=max_iter, tol=tol)
        theta = np.zeros(len(names), dtype=float)
        theta[base_to_output] = initial.beta
        nonseasonal = np.ones(len(base_names), dtype=bool)
        nonseasonal[harmonic_indices] = False

        def evaluate(parameters, rows):
            base_beta = parameters[base_to_output]
            seasonal_base = design[rows][:, harmonic_indices] @ base_beta[harmonic_indices]
            amplitude = np.ones(len(rows), dtype=float)
            for degree, idx in enumerate(growth_indices, start=1):
                amplitude += parameters[idx] * t[rows]**degree
            fixed = design[rows][:, nonseasonal] @ base_beta[nonseasonal]
            return fixed + seasonal_base * amplitude

        subset = np.asarray(initial.subset, dtype=int)
        converged = False
        iterations = 0
        for iterations in range(1, max_iter + 1):
            opt = least_squares(lambda parameters: response[valid[subset]] -
                                evaluate(parameters, valid[subset]), theta,
                                max_nfev=max(100, 20 * len(theta)),
                                xtol=max(tol, 1e-12), ftol=max(tol, 1e-12),
                                gtol=max(tol, 1e-12))
            theta = opt.x
            residual = response[valid] - evaluate(theta, valid)
            new_subset = np.argsort(residual**2, kind="stable")[:initial.h]
            if np.array_equal(np.sort(new_subset), np.sort(subset)):
                converged = True
                subset = new_subset
                break
            subset = new_subset
        opt = least_squares(lambda parameters: response[valid[subset]] -
                            evaluate(parameters, valid[subset]), theta,
                            max_nfev=max(100, 20 * len(theta)),
                            xtol=max(tol, 1e-12), ftol=max(tol, 1e-12),
                            gtol=max(tol, 1e-12))
        theta = opt.x
        residual = response[valid] - evaluate(theta, valid)
        subset = np.argsort(residual**2, kind="stable")[:initial.h]
        objective = float(np.sum(residual[subset]**2))
        fits.append((objective, position, design, valid, names, theta,
                     subset, initial, evaluate, converged, iterations))
    if not fits:
        raise ValueError("no candidate time-varying seasonal model produced a fit")
    (objective, position, design, valid, names, theta, subset, initial,
     evaluate, converged, iterations) = min(fits, key=lambda item: item[0])
    fitted = np.full(response.size, np.nan)
    raw_residual = np.full(response.size, np.nan)
    standardized = np.full(response.size, np.nan)
    fitted[valid] = evaluate(theta, valid)
    raw_residual[valid] = response[valid] - fitted[valid]
    scale = float(np.sqrt(objective / len(subset)))
    if scale > np.finfo(float).tiny:
        standardized[valid] = raw_residual[valid] / scale
    else:
        standardized[valid] = 0.0
    trimmed_selected = valid[subset]
    active = trimmed_selected
    if rew:
        cutoff = max(initial.scale * _cutoff(initial.h, len(valid), conflev),
                     100 * np.finfo(float).eps * max(1.0, np.max(np.abs(response))))
        candidate = valid[np.abs(raw_residual[valid]) <= cutoff]
        if candidate.size > len(theta):
            active = candidate
            opt = least_squares(
                lambda parameters: response[active] - evaluate(parameters, active),
                theta, max_nfev=max(100, 20 * len(theta)),
                xtol=max(tol, 1e-12), ftol=max(tol, 1e-12),
                gtol=max(tol, 1e-12),
            )
            theta = opt.x
            fitted[valid] = evaluate(theta, valid)
            raw_residual[valid] = response[valid] - fitted[valid]
    weights = np.zeros(response.size)
    weights[active] = 1.0
    scale = float(np.sqrt(np.sum(raw_residual[active]**2) /
                          max(active.size - len(theta), 1)))
    residual_jacobian = least_squares(
        lambda parameters: response[active] - evaluate(parameters, active),
        theta, max_nfev=max(100, 20 * len(theta)),
    ).jac
    df = max(len(active) - len(theta), 1)
    covariance = np.linalg.pinv(residual_jacobian.T @ residual_jacobian) * scale**2
    if scale > np.finfo(float).tiny:
        standardized[valid] = raw_residual[valid] / scale
    else:
        standardized[valid] = 0.0
    standard_error = np.sqrt(np.maximum(np.diag(covariance), 0))
    tstat = np.divide(theta, standard_error, out=np.full_like(theta, np.nan),
                      where=standard_error > 0)
    pvalue = 2 * student_t.sf(np.abs(tstat), df)
    coefficient_table = np.column_stack((theta, standard_error, tstat, pvalue))
    fitted_model = dict(model)
    fitted_model["lshift"] = 0 if position is None else position
    fitted_model["s"] = period
    base_names = [name for name in names if not name.startswith("varam")]
    harmonic_indices = np.array([i for i, name in enumerate(base_names)
                                 if name.startswith(("cos", "sin"))], dtype=int)
    base_to_output = np.array([names.index(name) for name in base_names], dtype=int)
    expanded_design = np.zeros((response.size, len(names)), dtype=float)
    expanded_design[:, base_to_output] = design
    amplitude = 1.0 + sum(
        theta[names.index(f"varam{degree}")] *
        np.arange(1, response.size + 1, dtype=float)**degree
        for degree in range(1, growth_order + 1)
    )
    seasonal_base = design[:, harmonic_indices] @ theta[base_to_output[harmonic_indices]]
    expanded_design[:, base_to_output[harmonic_indices]] *= amplitude[:, None]
    for degree in range(1, growth_order + 1):
        expanded_design[:, names.index(f"varam{degree}")] = seasonal_base * np.arange(1, response.size + 1, dtype=float)**degree
    return Result(method="LTSts", B=coefficient_table, beta=theta,
                  coefficient_names=names, h=initial.h, bs=valid[initial.bs],
                  subset=trimmed_selected, yhat=fitted, residuals=standardized,
                  raw_residuals=raw_residual, weights=weights, scale=scale,
                  conflev=conflev, outliers=np.setdiff1d(valid, active),
                  lshift=fitted_model["lshift"], objective=objective,
                  singsub=initial.singsub, model=fitted_model,
                  X=expanded_design,
                  y=response, valid=valid, covariance=covariance,
                  converged=converged, iterations=iterations, rew=bool(rew))


def _model_design(y, model, lshift=None):
    n = y.size
    time = np.arange(1, n + 1, dtype=float)
    columns, names = [], []

    trend = model.get("trend", 1)
    trend_empty = (trend is None or (isinstance(trend, str) and not trend.strip())
                   or np.size(trend) == 0)
    if not trend_empty:
        trend = integer(trend, "model.trend", minimum=0)
        if trend > 3:
            raise ValueError("model.trend must be between 0 and 3")
        if trend:
            columns.append(np.ones(n))
            names.append("intercept")
            for degree in range(1, trend + 1):
                columns.append(time**degree)
                names.append(f"trend{degree}")

    seasonal = model.get("seasonal", 0)
    if (seasonal is None or (isinstance(seasonal, str) and not seasonal.strip())
            or not np.size(seasonal)):
        seasonal = 0
    seasonal = integer(seasonal, "model.seasonal", minimum=0)
    if seasonal > 100:
        raise NotImplementedError("time-varying seasonal amplitudes require nonlinear robust fitting")
    period = float(model.get("s", 12))
    if not np.isfinite(period) or period <= 0:
        raise ValueError("model.s must be finite and positive")
    if seasonal > int(np.floor(period / 2)):
        raise ValueError("model.seasonal cannot exceed floor(model.s / 2)")
    for harmonic in range(1, seasonal + 1):
        columns.append(np.cos(2 * np.pi * harmonic * time / period))
        names.append(f"cos{harmonic}")
        if not (period.is_integer() and int(period) % 2 == 0 and harmonic == int(period) // 2):
            columns.append(np.sin(2 * np.pi * harmonic * time / period))
            names.append(f"sin{harmonic}")

    covariates = model.get("X", None)
    covariates_empty = (covariates is None or
                        (isinstance(covariates, str) and not covariates.strip()) or
                        np.size(covariates) == 0)
    if not covariates_empty:
        covariates = np.asarray(covariates, dtype=float)
        if covariates.ndim == 1:
            covariates = covariates[:, None]
        if covariates.ndim != 2 or covariates.shape[0] != n or not np.isfinite(covariates).all():
            raise ValueError("model.X must be a finite T-by-p matrix")
        columns.extend(covariates[:, j] for j in range(covariates.shape[1]))
        names.extend(f"X{j + 1}" for j in range(covariates.shape[1]))

    ar_lags = model.get("ARp", None)
    if ar_lags is not None and np.size(ar_lags):
        lags = np.asarray(ar_lags, dtype=float).reshape(-1)
        if not np.isfinite(lags).all() or np.any(lags < 0) or np.any(lags != np.floor(lags)):
            raise ValueError("model.ARp must contain nonnegative integer lags")
        lags = np.unique(lags[lags > 0].astype(int))
        for lag in lags:
            if lag >= n:
                raise ValueError("model.ARp lags must be shorter than the series")
            lagged = np.full(n, np.nan)
            lagged[lag:] = y[:-lag]
            columns.append(lagged)
            names.append(f"AR{lag}")
    else:
        lags = np.empty(0, dtype=int)

    if lshift is not None:
        columns.append((time >= lshift).astype(float))
        names.append("level_shift")

    X = np.column_stack(columns) if columns else np.empty((n, 0))
    first = int(np.max(lags)) if lags.size else 0
    valid = np.arange(first, n)
    valid = valid[np.isfinite(X[valid]).all(axis=1)]
    if X.shape[1] == 0:
        raise ValueError("the selected model has no estimable terms")
    return X, valid, names


def LTSts(y, *, model=None, h=None, bdp=None, nsamp=1000, conflev=0.975,
          random_state=None, max_iter=50, tol=1e-8, rew=True):
    """Estimate a robust trend and seasonality model with LTS.

    ``model`` is a mapping with ``trend`` (0--3), ``seasonal`` (fixed
    harmonic count), ``s`` (period), optional ``X`` covariates, ``ARp`` lags,
    and ``lshift`` (0, one position, candidate positions, or -1 to search).
    Level-shift candidates are compared by trimmed squared residuals. Array
    indices such as ``outliers`` and ``bs`` are zero-based; ``model.lshift``
    stays one-based. Seasonal values above 100 encode a polynomially varying
    common amplitude, up to cubic order. Nonlinear residual autoregression is
    unsupported.
    """
    response = np.asarray(y, dtype=float)
    if response.ndim == 2 and 1 in response.shape:
        response = response.reshape(-1)
    if response.ndim != 1 or response.size < 3 or not np.isfinite(response).all():
        raise ValueError("y must be a finite vector with at least three observations")
    model = {} if model is None else dict(model)
    seasonal_spec = model.get("seasonal", 0)
    if seasonal_spec is not None and np.size(seasonal_spec):
        seasonal_value = integer(seasonal_spec, "model.seasonal", minimum=0)
        growth_order, harmonics = (divmod(seasonal_value, 100)
                                    if seasonal_value > 100 else (0, seasonal_value))
        if seasonal_value > 100 and growth_order > 0:
            return _fit_time_varying_seasonality(
                response, model, growth_order, harmonics, h, bdp, nsamp,
                conflev, random_state, max_iter, tol, rew,
            )
    shift_spec = model.get("lshift", 0)
    if shift_spec is None or not np.size(shift_spec):
        candidates = [None]
    elif np.isscalar(shift_spec) and float(shift_spec) == 0:
        candidates = [None]
    elif np.isscalar(shift_spec) and float(shift_spec) == -1:
        base, valid, _ = _model_design(response, model)
        p = base.shape[1]
        candidates = list(range(p + 1, response.size - p + 1))
        if not candidates:
            raise ValueError("the series is too short to search for a level shift")
    else:
        raw = np.asarray(shift_spec, dtype=float).reshape(-1)
        if not np.isfinite(raw).all() or np.any(raw < 1) or np.any(raw > response.size) or np.any(raw != np.floor(raw)):
            raise ValueError("model.lshift must contain valid one-based positions, 0, or -1")
        candidates = list(dict.fromkeys(raw.astype(int).tolist()))

    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    fits = []
    for position in candidates:
        design, valid, names = _model_design(response, model, lshift=position)
        if valid.size <= design.shape[1] or np.linalg.matrix_rank(design[valid]) < design.shape[1]:
            continue
        fit = LXS(response[valid], design[valid], lms=2, h=h, bdp=bdp,
                  nsamp=nsamp, intercept=False, rew=rew, conflev=conflev,
                  random_state=rng, max_iter=max_iter, tol=tol)
        fits.append((float(fit.objective), position, fit, design, valid, names))
    if not fits:
        raise ValueError("no candidate model produced a full-rank robust fit")
    objective, position, fit, design, valid, names = min(fits, key=lambda item: item[0])

    fitted = np.full(response.size, np.nan)
    raw_residual = np.full(response.size, np.nan)
    standardized_residual = np.full(response.size, np.nan)
    fitted[valid] = design[valid] @ fit.beta
    raw_residual[valid] = fit.raw_residuals
    standardized_residual[valid] = fit.residuals
    weights = np.zeros(response.size)
    weights[valid] = fit.weights
    outliers = valid[np.asarray(fit.outliers, dtype=int)]
    subset = valid[np.asarray(fit.subset, dtype=int)]
    seed = valid[np.asarray(fit.bs, dtype=int)]

    active = valid[weights[valid] > 0]
    covariance = np.full((fit.beta.size, fit.beta.size), np.nan)
    if active.size > fit.beta.size and np.linalg.matrix_rank(design[active]) == fit.beta.size:
        covariance = fit.scale**2 * np.linalg.inv(design[active].T @ design[active])
    standard_error = np.sqrt(np.maximum(np.diag(covariance), 0))
    tstat = np.divide(fit.beta, standard_error,
                      out=np.full_like(fit.beta, np.nan), where=standard_error > 0)
    pvalue = 2 * student_t.sf(np.abs(tstat), max(active.size - fit.beta.size, 1))
    coefficient_table = np.column_stack((fit.beta, standard_error, tstat, pvalue))

    fitted_model = dict(model)
    fitted_model["lshift"] = 0 if position is None else position
    fitted_model["s"] = float(model.get("s", 12))
    return Result(method="LTSts", B=coefficient_table, beta=fit.beta,
                  coefficient_names=names, h=fit.h, bs=seed, subset=subset,
                  yhat=fitted, residuals=standardized_residual,
                  raw_residuals=raw_residual,
                  weights=weights, scale=fit.scale, conflev=fit.conflev,
                  outliers=outliers, lshift=fitted_model["lshift"],
                  objective=objective, singsub=fit.singsub, model=fitted_model,
                  X=design, y=response, valid=valid, covariance=covariance,
                  converged=fit.converged, iterations=fit.iterations)
