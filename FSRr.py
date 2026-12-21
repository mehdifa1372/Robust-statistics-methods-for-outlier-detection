"""Fit a reweighted regression model from forward-search outlier results."""
import numpy as np
from scipy.stats import t

from ._common import Result, least_squares, probability, regression_data
from .FSR import FSR
from .predci import predci


def FSRr(y, X, *, intercept=True, alpha=0.01, R2th=1.0,
         fullreweight=True, nsamp=500, random_state=None,
         initial_subset=None, init=None, bonflev=None, xnew=None):
    """Detect and reweight regression outliers using a Forward Search fit.

    Returns the initial and reweighted coefficients, outlier indices, and
    studentized residuals with two-sided t probabilities. Missing rows are
    omitted from fitting and are marked NaN in the residual output. If
    ``xnew`` is given, predictions and pointwise prediction intervals are
    included in the result.
    """
    alpha = probability(alpha, "alpha")
    R2th = float(R2th)
    if not np.isfinite(R2th) or not 0 <= R2th <= 1:
        raise ValueError("R2th must lie in [0, 1]")
    if not isinstance(fullreweight, (bool, np.bool_)):
        raise ValueError("fullreweight must be boolean")

    response = np.asarray(y, dtype=float)
    if response.ndim == 2 and 1 in response.shape:
        response = response.reshape(-1)
    predictors = np.asarray(X, dtype=float)
    if predictors.ndim == 1:
        predictors = predictors[:, None]
    if response.ndim != 1 or predictors.ndim != 2 or predictors.shape[0] != response.size:
        raise ValueError("X and y must have the same number of observations")
    if not isinstance(intercept, (bool, np.bool_)):
        raise ValueError("intercept must be boolean")
    valid = np.isfinite(response) & np.isfinite(predictors).all(axis=1)
    units = np.flatnonzero(valid)
    yclean, design = regression_data(response[valid], predictors[valid], intercept)
    n, p = design.shape
    if n <= p + 2:
        raise ValueError("FSRr requires more than p + 2 complete observations")

    clean_subset = initial_subset
    if initial_subset is not None:
        raw_subset = np.asarray(initial_subset)
        if raw_subset.ndim != 1 or not np.issubdtype(raw_subset.dtype, np.integer):
            raise ValueError("initial_subset must contain zero-based integer indices")
        original_to_clean = np.full(response.size, -1, dtype=int)
        original_to_clean[units] = np.arange(units.size)
        if np.any(raw_subset < 0) or np.any(raw_subset >= response.size) or np.any(~valid[raw_subset]):
            raise ValueError("initial_subset must refer to complete input rows")
        clean_subset = original_to_clean[raw_subset]
    search = FSR(yclean, predictors[valid], intercept=intercept, nsamp=nsamp,
                 random_state=random_state, initial_subset=clean_subset,
                 init=init, conflev=1.0 - alpha, bonflev=bonflev)
    fs_indices = np.asarray(search.outliers, dtype=int).reshape(-1)
    initial_outliers = units[fs_indices]
    initial_mask = np.ones(n, dtype=bool)
    initial_mask[fs_indices] = False
    if initial_mask.sum() <= p + 1:
        raise ValueError("Forward Search left too few observations for reweighting")

    def fit_and_residuals(mask):
        if mask.sum() <= p + 1:
            raise ValueError("Reweighting left too few observations for regression")
        beta = least_squares(design[mask], yclean[mask])
        residual = yclean - design @ beta
        df = int(mask.sum() - p)
        sse = float(residual[mask] @ residual[mask])
        sst = float(np.sum((yclean[mask] - yclean[mask].mean()) ** 2))
        mse = sse / df
        if R2th < 1 and sst > 0:
            mse = max(mse, (1.0 - R2th) * sst / df)
        inverse = np.linalg.inv(design[mask].T @ design[mask])
        leverage = np.einsum("ij,jk,ik->i", design, inverse, design)
        factors = np.where(mask, 1.0 - leverage, 1.0 + leverage)
        factors = np.maximum(factors, np.finfo(float).eps)
        denominator = np.sqrt(mse * factors)
        studentized = np.divide(residual, denominator, out=np.zeros_like(residual), where=denominator > 0)
        if mse == 0:
            studentized[residual != 0] = np.sign(residual[residual != 0]) * np.inf
        pvalues = 2.0 * t.sf(np.abs(studentized), df)
        return beta, residual, mse, df, inverse, studentized, pvalues

    first = fit_and_residuals(initial_mask)
    candidate = first[6] < alpha
    if not fullreweight:
        candidate &= np.isin(np.arange(n), fs_indices)
    reweighted_mask = ~candidate
    if reweighted_mask.sum() <= p + 1:
        raise ValueError("Reweighting rule left too few observations for regression")
    final = fit_and_residuals(reweighted_mask)
    final_studentized, final_pvalues = final[5], final[6]

    residual_full = np.full(response.shape, np.nan)
    studentized_full = np.full(response.shape, np.nan)
    pvalues_full = np.full(response.shape, np.nan)
    residual_full[units] = final[1]
    studentized_full[units] = final_studentized
    pvalues_full[units] = final_pvalues
    outliersr = units[np.flatnonzero(candidate)]
    result = Result(method="FSRr", **{"class": "FSRr"},
                    outliers=initial_outliers,
                    outliersr=outliersr if outliersr.size else np.nan,
                    beta=np.asarray(search.beta), betar=final[0],
                    rstud=np.column_stack((studentized_full, pvalues_full)),
                    residuals=residual_full, pvalues=pvalues_full,
                    scale=float(search.scale), scaler=float(np.sqrt(final[2])),
                    weights=np.zeros(response.size, dtype=bool),
                    reweighted_weights=np.zeros(response.size, dtype=bool),
                    alpha=alpha, R2th=R2th, fullreweight=bool(fullreweight),
                    units=units, y=yclean.copy(), X=design.copy())
    result.reweighted_weights[units] = reweighted_mask
    result.weights[:] = result.reweighted_weights

    if xnew is not None:
        new = np.asarray(xnew, dtype=float)
        if new.ndim == 1:
            new = new[:, None]
        if new.ndim != 2 or new.shape[1] != predictors.shape[1] or not np.isfinite(new).all():
            raise ValueError("xnew must be a finite matrix with the predictor column count")
        new_design = np.column_stack((np.ones(new.shape[0]), new)) if intercept else new
        if new_design.shape[1] != p:
            raise ValueError("xnew design does not match the fitted model")
        covariance = final[2] * final[4]
        prediction, intervals = predci(new_design, final[0], covariance, final[2],
                                        final[3], alpha, False, True, bool(intercept))
        result.xnew = new.copy()
        result.ypred = prediction
        result.yci = intervals
    return result
