"""Compute confidence bands for heteroskedastic linear regression."""
import numpy as np
from scipy.stats import norm

from ._common import Result
from .regressH import regressH


def forecastH(y, X, Z, *, bsb=None, conflev=0.95, intercept=True,
              typeH="art", outH=None, selcolX=0):
    """Calculate fitted values and confidence bands for a heteroskedastic fit.

    The output contains predictions on the original response scale and on
    the variance-standardized scale. Rows with nonfinite response or
    predictors are omitted. When supplied, ``bsb`` selects the zero-based
    observations used to estimate the regression coefficients.

    Parameters
    ----------
    y : array_like, shape (n,)
        Response values.
    X : array_like, shape (n, q)
        Mean-model predictors, without a constant column.
    Z : array_like
        Variance predictors with ``n`` rows, or zero-based indices of columns
        in ``X``.
    bsb : array_like of int, optional
        Zero-based observation indices used to fit the model. Defaults to
        every usable row.
    conflev : float, default=0.95
        Two-sided confidence level.
    intercept : bool, default=True
        Include a constant in the mean regression.
    typeH : {"art", "har"}, default="art"
        Additive or Harvey log-linear variance model.
    outH : mapping or object, optional
        Previously computed ``regressH`` result. Its ``Beta``, ``Gamma``,
        ``sigma2``, and ``typeH`` fields are used.
    selcolX : int, default=0
        Zero-based predictor column used to order the output bands.

    Returns
    -------
    Result
        ``conf`` and ``confW`` are sorted four-column arrays containing
        predictor, fitted value, lower band, and upper band. ``rowIndex``
        gives the corresponding rows of the input.
    """
    response = np.asarray(y, dtype=float).reshape(-1)
    predictors = np.asarray(X, dtype=float)
    if predictors.ndim == 1:
        predictors = predictors[:, None]
    if predictors.ndim != 2 or predictors.shape[0] != response.size:
        raise ValueError("X must have one row per response")
    n, q = predictors.shape
    if q == 0:
        raise ValueError("X must contain at least one predictor")
    selcolX = int(selcolX)
    if selcolX < 0 or selcolX >= q:
        raise ValueError("selcolX must be a zero-based column index of X")
    conflev = float(conflev)
    if not np.isfinite(conflev) or not 0 < conflev < 1:
        raise ValueError("conflev must lie strictly between zero and one")
    if not isinstance(intercept, (bool, np.bool_)):
        raise ValueError("intercept must be boolean")

    variance_input = np.asarray(Z, dtype=float)
    if variance_input.ndim == 2 and variance_input.shape[0] == n:
        variance_matrix = variance_input
        variance_is_matrix = True
    elif variance_input.ndim == 1 and variance_input.size == n:
        variance_matrix = variance_input[:, None]
        variance_is_matrix = True
    else:
        indices = variance_input.reshape(-1)
        if (not np.isfinite(indices).all()
                or np.any(indices != np.floor(indices))):
            raise ValueError("Z must be a variance-predictor matrix or integer column indices")
        indices = indices.astype(int)
        if np.any(indices < 0) or np.any(indices >= q):
            raise ValueError("Z indices must be zero-based columns of X")
        variance_matrix = predictors[:, indices]
        variance_is_matrix = True

    valid = np.isfinite(response) & np.isfinite(predictors).all(axis=1)
    valid &= np.isfinite(variance_matrix).all(axis=1)
    row_index = np.flatnonzero(valid)
    if row_index.size <= q + int(bool(intercept)):
        raise ValueError("too few complete observations for the regression design")
    Xvalid = predictors[valid]
    yvalid = response[valid]
    Zvalid = variance_matrix[valid]
    mean_design = np.column_stack((np.ones(row_index.size), Xvalid)) if intercept else Xvalid

    if bsb is None:
        fit_mask = np.ones(row_index.size, dtype=bool)
    else:
        raw_bsb = np.asarray(bsb)
        if raw_bsb.ndim != 1 or not np.isfinite(raw_bsb.astype(float)).all():
            raise ValueError("bsb must be a one-dimensional vector of valid row indices")
        bsb_array = raw_bsb.astype(int)
        if np.any(bsb_array != raw_bsb) or np.any(bsb_array < 0) or np.any(bsb_array >= n):
            raise ValueError("bsb must contain zero-based indices into y")
        if np.unique(bsb_array).size != bsb_array.size:
            raise ValueError("bsb must not contain repeated row indices")
        fit_mask = np.isin(row_index, bsb_array)
    if fit_mask.sum() <= mean_design.shape[1]:
        raise ValueError("bsb must contain more usable observations than mean coefficients")

    if outH is None:
        fit = regressH(yvalid[fit_mask], Xvalid[fit_mask], Zvalid[fit_mask],
                       typeH=typeH, intercept=intercept)
    else:
        fit = outH
        typeH = _field(fit, "typeH", typeH)
    typeH = str(typeH).strip().lower()
    if typeH not in {"art", "har"}:
        raise ValueError("typeH must be 'art' or 'har'")

    gamma = np.asarray(_field(fit, "Gamma"), dtype=float)
    gamma = gamma[:, 0] if gamma.ndim == 2 else gamma.reshape(-1)
    beta_table = np.asarray(_field(fit, "Beta"), dtype=float)
    beta = beta_table[:, 0] if beta_table.ndim == 2 else beta_table.reshape(-1)
    expected_p = mean_design.shape[1]
    if beta.size != expected_p or gamma.size != Zvalid.shape[1] + 1:
        raise ValueError("outH coefficient dimensions do not match X and Z")

    variance_linear = gamma[0] + Zvalid @ gamma[1:]
    if typeH == "art":
        variance_factor = 1.0 + np.exp(np.clip(variance_linear, -8, 8))
        sigma2 = float(_field(fit, "sigma2"))
    else:
        variance_factor = np.exp(np.clip(Zvalid @ gamma[1:], -20, 20))
        sigma2 = float(_field(fit, "sigma2", np.exp(np.clip(gamma[0], -20, 20))))
    if not np.isfinite(sigma2) or sigma2 <= 0:
        raise ValueError("the fitted variance scale must be finite and positive")
    root_weight = 1.0 / np.sqrt(variance_factor)
    fit_design = mean_design[fit_mask] * root_weight[fit_mask, None]
    covariance = np.linalg.pinv(fit_design.T @ fit_design)
    beta_refit = np.linalg.lstsq(
        fit_design, yvalid[fit_mask] * root_weight[fit_mask], rcond=None
    )[0]
    if outH is not None and not np.allclose(beta_refit, beta, rtol=1e-6, atol=1e-8):
        beta_refit = beta

    fitted = mean_design @ beta_refit
    transformed_design = mean_design * root_weight[:, None]
    leverage = np.einsum("ij,jk,ik->i", transformed_design, covariance, transformed_design)
    standard_error = np.sqrt(np.maximum(sigma2 * (1 + leverage), 0))
    quantile = float(norm.ppf(1 - (1 - conflev) / 2))
    lower_w = fitted * root_weight - quantile * standard_error
    upper_w = fitted * root_weight + quantile * standard_error
    lower = lower_w / root_weight
    upper = upper_w / root_weight

    order = np.argsort(Xvalid[:, selcolX], kind="stable")
    x_ordered = Xvalid[order, selcolX]
    conf = np.column_stack((x_ordered, fitted[order], lower[order], upper[order]))
    conf_w = np.column_stack((x_ordered * root_weight[order],
                              fitted[order] * root_weight[order],
                              lower_w[order], upper_w[order]))
    return Result(conf=conf, confW=conf_w, rowIndex=row_index[order],
                  beta=beta_refit, Gamma=gamma, variance=sigma2 * variance_factor,
                  fit=fit, typeH=typeH, conflev=conflev)


def _field(result, name, default=None):
    if isinstance(result, dict):
        if name in result:
            return result[name]
    elif hasattr(result, name):
        return getattr(result, name)
    if default is not None:
        return default
    raise ValueError(f"outH must provide a {name!r} field")
