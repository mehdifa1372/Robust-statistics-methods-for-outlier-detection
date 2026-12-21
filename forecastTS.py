"""Forecast fixed seasonal trend models fitted by LTSts."""

import numpy as np
from scipy.stats import norm

from ._common import Result, integer, probability


def forecastTS(outEST, *, model=None, nfore=24, conflev=0.99):
    """Forecast a fitted ``LTSts`` model and return pointwise confidence bands.

    ``model`` may provide covariates for the full observed and forecast
    horizon. When the fitted model has external predictors, their future rows
    are required. The returned component vectors cover the observed and
    forecast periods. Plotting, date labels, and file output are omitted.
    """
    if not isinstance(outEST, dict) or outEST.get("method") != "LTSts":
        raise ValueError("outEST must be the result returned by LTSts")
    nfore = integer(nfore, "nfore")
    conflev = probability(conflev, "conflev", upper=1.0)
    y = np.asarray(outEST["y"], dtype=float).reshape(-1)
    n = y.size
    total = n + nfore
    fitted_model = dict(outEST.get("model", {}))
    if model is not None:
        fitted_model.update(dict(model))
    beta = np.asarray(outEST["beta"], dtype=float).reshape(-1)
    names = list(outEST["coefficient_names"])
    if len(names) != beta.size:
        raise ValueError("outEST coefficient names do not match the fitted coefficients")

    time = np.arange(1, total + 1, dtype=float)
    columns, column_names = [], []
    trend_order = fitted_model.get("trend", 1)
    if trend_order is not None and np.size(trend_order):
        trend_order = integer(trend_order, "model.trend", minimum=0)
        if trend_order > 3:
            raise ValueError("model.trend must be between 0 and 3")
        if trend_order:
            columns.append(np.ones(total))
            column_names.append("intercept")
            for degree in range(1, trend_order + 1):
                columns.append(time**degree)
                column_names.append(f"trend{degree}")

    seasonal = fitted_model.get("seasonal", 0)
    if seasonal is None or (isinstance(seasonal, str) and not seasonal.strip()) or not np.size(seasonal):
        seasonal = 0
    seasonal = integer(seasonal, "model.seasonal", minimum=0)
    growth_order, harmonics = (divmod(seasonal, 100)
                                if seasonal > 100 else (0, seasonal))
    if harmonics > 99 or growth_order > 3 or (seasonal > 100 and harmonics == 0):
        raise ValueError("model.seasonal must encode up to 99 harmonics and cubic amplitude")
    period = float(fitted_model.get("s", 12))
    if not np.isfinite(period) or period <= 0 or harmonics > int(np.floor(period / 2)):
        raise ValueError("model.s and model.seasonal do not define a valid fixed seasonality")
    for harmonic in range(1, harmonics + 1):
        columns.append(np.cos(2 * np.pi * harmonic * time / period))
        column_names.append(f"cos{harmonic}")
        if not (period.is_integer() and int(period) % 2 == 0 and harmonic == int(period) // 2):
            columns.append(np.sin(2 * np.pi * harmonic * time / period))
            column_names.append(f"sin{harmonic}")
    for degree in range(1, growth_order + 1):
        columns.append(np.zeros(total))
        column_names.append(f"varam{degree}")

    covariates = fitted_model.get("X", None)
    covariates_empty = (covariates is None or
                        (isinstance(covariates, str) and not covariates.strip()) or
                        np.size(covariates) == 0)
    if covariates_empty:
        covariates = np.empty((total, 0))
    else:
        covariates = np.asarray(covariates, dtype=float)
        if covariates.ndim == 1:
            covariates = covariates[:, None]
        if covariates.ndim != 2 or covariates.shape[1] == 0 or not np.isfinite(covariates).all():
            raise ValueError("model.X must be a finite matrix with one column per predictor")
        if covariates.shape[0] != total:
            raise ValueError("model.X must include rows for all observations and forecast periods")
    columns.extend(covariates[:, j] for j in range(covariates.shape[1]))
    column_names.extend(f"X{j + 1}" for j in range(covariates.shape[1]))

    ar_lags = fitted_model.get("ARp", None)
    if ar_lags is None or not np.size(ar_lags):
        lags = np.empty(0, dtype=int)
    else:
        raw_lags = np.asarray(ar_lags, dtype=float).reshape(-1)
        if not np.isfinite(raw_lags).all() or np.any(raw_lags < 0) or np.any(raw_lags != np.floor(raw_lags)):
            raise ValueError("model.ARp must contain nonnegative integer lags")
        lags = np.unique(raw_lags[raw_lags > 0].astype(int))
        for lag in lags:
            column = np.full(total, np.nan)
            columns.append(column)
            column_names.append(f"AR{lag}")

    shift_position = int(outEST.get("lshift", 0) or 0)
    if shift_position:
        columns.append((time >= shift_position).astype(float))
        column_names.append("level_shift")
    design = np.column_stack(columns)
    if column_names != names:
        raise ValueError("model terms differ from the terms used to estimate outEST")

    design = design.astype(float, copy=False)
    history = list(y)
    ar_columns = [(names.index(f"AR{lag}"), lag) for lag in lags]
    point = np.full(total, np.nan)
    prediction_jacobian = design.copy()
    for i in range(total):
        if any(i < lag for _, lag in ar_columns):
            continue
        for column, lag in ar_columns:
            design[i, column] = history[i - lag]
        prediction_jacobian[i] = design[i]
        point[i] = design[i] @ beta
        if growth_order:
            harmonic_indices = [j for j, name in enumerate(names)
                                if name.startswith(("cos", "sin"))]
            growth_indices = [names.index(f"varam{degree}")
                              for degree in range(1, growth_order + 1)]
            seasonal_base = sum(
                design[i, j] * beta[j] for j in harmonic_indices
            )
            amplitude_delta = sum(
                beta[idx] * time[i]**degree
                for degree, idx in enumerate(growth_indices, start=1)
            )
            amplitude = 1.0 + amplitude_delta
            point[i] += seasonal_base * (amplitude - 1.0)
            prediction_jacobian[i, harmonic_indices] *= amplitude
            for degree, idx in enumerate(growth_indices, start=1):
                prediction_jacobian[i, idx] = seasonal_base * time[i]**degree
        if i >= n:
            history.append(point[i])

    component_vectors = {"trend": np.zeros(total), "seasonal": np.zeros(total),
                         "lshift": np.zeros(total), "Xexpl": np.zeros(total),
                         "XAR": np.zeros(total)}
    for j, name in enumerate(names):
        if name.startswith("varam"):
            continue
        if name == "intercept" or name.startswith("trend"):
            component = "trend"
        elif name.startswith(("cos", "sin")):
            component = "seasonal"
        elif name == "level_shift":
            component = "lshift"
        elif name.startswith("AR"):
            component = "XAR"
        elif name.startswith("X"):
            component = "Xexpl"
        else:
            raise ValueError(f"unrecognized fitted model term: {name}")
        component_vectors[component] += design[:, j] * beta[j]
    if growth_order:
        seasonal_base = sum(
            design[:, j] * beta[j] for j, name in enumerate(names)
            if name.startswith(("cos", "sin"))
        )
        amplitude = 1.0 + sum(
            beta[names.index(f"varam{degree}")] * time**degree
            for degree in range(1, growth_order + 1)
        )
        component_vectors["seasonal"] = seasonal_base * amplitude

    covariance = np.asarray(outEST.get("covariance"), dtype=float)
    scale = float(outEST["scale"])
    if covariance.shape != (beta.size, beta.size) or not np.isfinite(covariance).all():
        standard_error = np.full(total, np.nan)
    else:
        prediction_variance = np.einsum("ij,jk,ik->i", prediction_jacobian,
                                        covariance, prediction_jacobian)
        standard_error = np.sqrt(np.maximum(prediction_variance + scale**2, 0.0))
        standard_error[~np.isfinite(point)] = np.nan
    critical = norm.ppf((1 + conflev) / 2)
    lower, upper = point - critical * standard_error, point + critical * standard_error
    signal = sum(component_vectors.values())
    return Result(signal=signal, forecast=point[n:], lower=lower, upper=upper,
                  standard_error=standard_error, trend=component_vectors["trend"],
                  seasonal=component_vectors["seasonal"], lshift=component_vectors["lshift"],
                  Xexpl=component_vectors["Xexpl"], XAR=component_vectors["XAR"],
                  model=fitted_model, nfore=nfore, conflev=conflev)
