"""Estimate regression coefficients for trend and seasonal time-series models."""

import numpy as np
from scipy.stats import t as student_t

from ._common import Result, probability
from .LTSts import _model_design


def regressts(y, *, model=None, conflev=0.95):
    """Fit a linear time-series regression model by least squares.

    ``model`` accepts trend, harmonic seasonality, covariates, autoregressive
    lags, and level-shift settings. Missing responses and rows with unavailable
    lagged values are omitted from fitting; returned fitted values and residuals
    retain the original series length.
    """
    response = np.asarray(y, dtype=float)
    if response.ndim == 2 and 1 in response.shape:
        response = response.reshape(-1)
    if response.ndim != 1 or response.size < 3:
        raise ValueError("y must be a vector with at least three observations")
    model = {} if model is None else dict(model)
    conflev = probability(conflev, "conflev")

    shift_spec = model.get("lshift", 0)
    if shift_spec is None or not np.size(shift_spec):
        candidates = [None]
    elif np.isscalar(shift_spec) and float(shift_spec) == 0:
        candidates = [None]
    elif np.isscalar(shift_spec) and float(shift_spec) == -1:
        base, _, _ = _model_design(response, model)
        p = base.shape[1]
        candidates = list(range(p + 1, response.size - p + 1))
        if not candidates:
            raise ValueError("the series is too short to search for a level shift")
    else:
        raw = np.asarray(shift_spec, dtype=float).reshape(-1)
        if (not np.isfinite(raw).all() or np.any(raw < 1)
                or np.any(raw > response.size) or np.any(raw != np.floor(raw))):
            raise ValueError("model.lshift must contain valid one-based positions, 0, or -1")
        candidates = list(dict.fromkeys(raw.astype(int).tolist()))

    candidates_fit = []
    for position in candidates:
        design, valid, names = _model_design(response, model, lshift=position)
        valid = valid[np.isfinite(response[valid])]
        if valid.size <= design.shape[1]:
            continue
        if np.linalg.matrix_rank(design[valid]) < design.shape[1]:
            continue
        beta = np.linalg.lstsq(design[valid], response[valid], rcond=None)[0]
        residual = response[valid] - design[valid] @ beta
        candidates_fit.append((float(residual @ residual), position,
                               design, valid, names, beta, residual))
    if not candidates_fit:
        raise ValueError("no candidate model has enough full-rank complete observations")
    sse, position, design, valid, names, beta, fit_residual = min(
        candidates_fit, key=lambda fit: fit[0]
    )

    n, p = valid.size, beta.size
    degrees = n - p
    scale2 = float(sse / degrees)
    covariance = scale2 * np.linalg.inv(design[valid].T @ design[valid])
    standard_error = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    tstat = np.divide(beta, standard_error, out=np.full_like(beta, np.nan),
                      where=standard_error > 0)
    pvalue = 2 * student_t.sf(np.abs(tstat), degrees)
    critical = student_t.ppf((1 + conflev) / 2, degrees)
    intervals = np.column_stack((beta - critical * standard_error,
                                 beta + critical * standard_error))

    fitted = np.full(response.size, np.nan)
    residuals = np.full(response.size, np.nan)
    standardized = np.full(response.size, np.nan)
    fitted[valid] = design[valid] @ beta
    residuals[valid] = fit_residual
    if scale2 > np.finfo(float).tiny:
        standardized[valid] = fit_residual / np.sqrt(scale2)
    else:
        tolerance = 100 * np.finfo(float).eps * max(1.0, np.max(np.abs(response[valid])))
        standardized[valid] = np.where(np.abs(fit_residual) <= tolerance, 0.0, np.inf)
    outliers = valid[np.abs(standardized[valid]) > student_t.ppf(
        (1 + conflev) / 2, degrees
    )]
    fitted_model = dict(model)
    fitted_model["lshift"] = 0 if position is None else position

    return Result(
        method="regressts", B=np.column_stack((beta, standard_error, tstat, pvalue)),
        beta=beta, coefficient_names=names, covariance=covariance,
        confidence_intervals=intervals, scale=float(np.sqrt(scale2)),
        scale2=scale2, fitted=fitted, yhat=fitted, residuals=residuals,
        standardized_residuals=standardized, outliers=outliers,
        valid=valid, rowIndex=valid, model=fitted_model, X=design, y=response,
        n=n, p=p, df=degrees, sse=sse, conflev=conflev,
        class_name="regressts", class_="regressts",
        **{"class": "regressts"},
    )


__all__ = ["regressts"]
