"""Reweight a Bayesian regression Forward Search fit."""

import numpy as np
from scipy.stats import t

from ._common import Result, probability
from ._input_checks import _design
from .FSRB import FSRB
from .regressB import regressB


def _studentized(response, design, model, subset, R2th):
    """Compute internal and external Bayesian predictive residual scores."""
    beta = np.asarray(model.beta1, dtype=float)
    residual = response - design @ beta
    covariance = np.asarray(model.covbeta1) * float(model.tau1)
    leverage = np.einsum("ij,jk,ik->i", design, covariance, design)
    scale2 = float(model.sigma21)
    m, p = len(subset), design.shape[1]
    if R2th < 1 and m > p:
        ys = response[subset]
        sst = float(np.sum((ys - ys.mean())**2))
        scale2 = max(scale2, (1-R2th) * sst / (m-p))
    score = np.empty(response.size)
    outside = np.ones(response.size, dtype=bool)
    outside[subset] = False
    score[outside] = np.asarray(model.res)[outside, 1]
    internal_factor = np.maximum(1-leverage[subset], np.finfo(float).eps)
    score[subset] = residual[subset] / np.sqrt(scale2 * internal_factor)
    if scale2 != model.sigma21:
        score[outside] *= np.sqrt(float(model.sigma21) / scale2)
    return score


def FSRBr(y, X, beta0=None, R=None, tau0=1e-6, n0=1, *,
          intercept=True, alpha=0.01, R2th=1.0, fullreweight=True,
          bsb=None, init=None, bonflev=None, bsbsteps=None):
    """Return initial and reweighted Bayesian regression fits.

    ``alpha`` sets the two-sided posterior residual screening level.
    ``R2th`` optionally raises the residual variance used for screening, and
    ``fullreweight=False`` restricts new exclusions to rows signaled by FSRB.
    Row indices use zero-based Python indexing. Plotting and prediction plots
    are omitted.
    """
    alpha = probability(alpha, "alpha")
    R2th = float(R2th)
    if not np.isfinite(R2th) or not 0 <= R2th <= 1:
        raise ValueError("R2th must lie in [0, 1]")
    if not isinstance(fullreweight, (bool, np.bool_)):
        raise ValueError("fullreweight must be boolean")

    response, design, n, p = _design(y, X, intercept, False,
                                     remove_duplicate_constants=False)
    if n <= p+2:
        raise ValueError("FSRBr requires more than p+2 complete observations")
    prior_mean = np.zeros(p) if beta0 is None else np.asarray(beta0, dtype=float).reshape(-1)
    prior_info = np.eye(p) if R is None else np.asarray(R, dtype=float)
    if prior_mean.shape != (p,) or prior_info.shape != (p, p):
        raise ValueError("beta0 and R dimensions must match the design")

    # Convert the supplied subset to the same complete-case row numbering.
    raw_y = np.asarray(y, dtype=float).reshape(-1)
    raw_X = np.asarray(X, dtype=float)
    if raw_X.ndim == 1:
        raw_X = raw_X[:, None]
    valid = np.isfinite(raw_y) & np.isfinite(raw_X).all(axis=1)
    row_index = np.flatnonzero(valid)
    start = bsb
    if bsb is not None and not (np.isscalar(bsb) and bsb == 0):
        start_arr = np.asarray(bsb, dtype=int).reshape(-1)
        if np.any(start_arr < 0) or np.any(start_arr >= row_index.size):
            raise ValueError("bsb indices must address the complete-case data")
        start = start_arr

    search = FSRB(response, raw_X[valid], prior_mean, prior_info, tau0, n0,
                  bsb=start, init=init, intercept=intercept,
                  bonflev=bonflev, bsbsteps=bsbsteps)
    signal_units = np.asarray(search.outliers, dtype=float).reshape(-1)
    initial_outliers = signal_units[np.isfinite(signal_units)].astype(int)
    initial_mask = np.ones(n, dtype=bool)
    initial_mask[initial_outliers] = False
    if initial_mask.sum() <= p+1:
        raise ValueError("FSRB left too few observations for reweighting")

    initial_fit = regressB(response, design, prior_mean, prior_info, tau0, n0,
                           intercept=False, bsb=np.flatnonzero(initial_mask))
    first_scores = _studentized(response, design, initial_fit,
                                np.flatnonzero(initial_mask), R2th)
    dof = float(n0 + initial_mask.sum() - p)
    first_pvalues = 2*t.sf(np.abs(first_scores), dof)
    candidate = first_pvalues < alpha
    if not fullreweight:
        candidate &= np.isin(np.arange(n), initial_outliers)
    final_mask = ~candidate
    if final_mask.sum() <= p+1:
        raise ValueError("Reweighting left too few observations for regression")

    final_fit = regressB(response, design, prior_mean, prior_info, tau0, n0,
                         intercept=False, bsb=np.flatnonzero(final_mask))
    final_scores = _studentized(response, design, final_fit,
                                np.flatnonzero(final_mask), R2th)
    final_dof = float(n0 + final_mask.sum() - p)
    final_pvalues = 2*t.sf(np.abs(final_scores), final_dof)
    full_residual = np.full(raw_y.size, np.nan)
    full_scores = np.full(raw_y.size, np.nan)
    full_pvalues = np.full(raw_y.size, np.nan)
    full_residual[row_index] = response - design @ np.asarray(final_fit.beta1)
    full_scores[row_index] = final_scores
    full_pvalues[row_index] = final_pvalues
    reweighted_outliers = row_index[np.flatnonzero(candidate)]
    weights = np.zeros(raw_y.size, dtype=bool)
    weights[row_index] = final_mask
    result = Result(**{"class": "FSRBr", "method": "FSRBr",
                       "outliers": row_index[initial_outliers] if initial_outliers.size else np.nan,
                       "outliersr": reweighted_outliers if reweighted_outliers.size else np.nan,
                       "beta": np.asarray(search.beta).copy(),
                       "betar": np.asarray(final_fit.beta1).copy(),
                       "rstud": np.column_stack((full_scores, full_pvalues)),
                       "residuals": full_residual, "pvalues": full_pvalues,
                       "scale": float(search.scale), "scaler": np.sqrt(final_fit.sigma21),
                       "weights": weights, "reweighted_weights": weights.copy(),
                       "alpha": alpha, "R2th": R2th,
                       "fullreweight": bool(fullreweight), "units": row_index,
                       "mdr": search.mdr, "Un": search.Un, "BB": search.BB})
    return result
