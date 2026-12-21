"""Compute separate Yeo-Johnson score tests for positive and negative responses."""
import numpy as np

from ._common import Result
from .ScoreYJ import _score_core


def ScoreYJpn(y, X, *, la=(-1, -0.5, 0, 0.5, 1), intercept=True):
    """Compute the positive-side and negative-side Yeo-Johnson score tests.

    Incomplete rows are omitted. The score is returned as a matrix with one
    row per transformation parameter and two columns: positive and negative
    observations. By default, an intercept is added to ``X``.
    """
    response = np.asarray(y, dtype=float)
    if response.ndim == 2 and 1 in response.shape:
        response = response.reshape(-1)
    if response.ndim != 1:
        raise ValueError("y must be a vector")
    design = np.asarray(X, dtype=float)
    if design.ndim == 1:
        design = design[:, None]
    if design.ndim != 2 or design.shape[0] != response.size or design.shape[1] == 0:
        raise ValueError("X must be a matrix with one row per response value")
    if not isinstance(intercept, (bool, np.bool_)):
        raise ValueError("intercept must be boolean")
    lambdas = np.asarray(la, dtype=float)
    if lambdas.ndim == 0:
        lambdas = lambdas.reshape(1)
    if lambdas.ndim != 1 or not lambdas.size or not np.isfinite(lambdas).all():
        raise ValueError("la must be a nonempty vector of finite values")

    valid = np.isfinite(response) & np.isfinite(design).all(axis=1)
    response, design = response[valid], design[valid]
    if intercept:
        design = np.column_stack((np.ones(response.size), design))
    n, p = design.shape
    if n <= p + 1 or np.linalg.matrix_rank(design) != p:
        raise ValueError("X must have full column rank and leave positive residual degrees of freedom")

    positive = response >= 0
    negative = ~positive
    log_v_pos = np.log1p(response[positive])
    log_v_neg = np.log1p(-response[negative])
    log_g_pos = float(log_v_pos.sum() / n)
    log_g_neg = float(-log_v_neg.sum() / n)
    log_g = log_g_pos + log_g_neg
    geometric = np.exp(log_g)
    scores = np.full((lambdas.size, 2), np.nan)

    for index, lam in enumerate(lambdas):
        z = response.copy()
        w_pos = np.empty(n)
        w_neg = np.empty(n)
        if abs(lam) > 1e-8:
            powered_pos = np.exp(lam * log_v_pos)
            q_pos = lam * np.exp((lam - 1) * log_g)
            transformed_pos = (powered_pos - 1) / q_pos
            k_pos = 1 / lam + log_g_pos
            w_pos[positive] = (powered_pos * (log_v_pos - k_pos) + k_pos) / q_pos
            z[positive] = transformed_pos
            w_neg[positive] = -transformed_pos * log_g_neg
        else:
            transformed_pos = geometric * log_v_pos
            z[positive] = transformed_pos
            w_pos[positive] = geometric * log_v_pos * (log_v_pos / 2 - log_g_pos)
            w_neg[positive] = -transformed_pos * log_g_neg

        if abs(lam - 2) > 1e-8:
            two_minus = 2 - lam
            powered_neg = np.exp(two_minus * log_v_neg)
            q_neg = two_minus * np.exp((lam - 1) * log_g)
            transformed_neg = (1 - powered_neg) / q_neg
            k_neg = log_g_neg - 1 / two_minus
            z[negative] = transformed_neg
            w_pos[negative] = -transformed_neg * log_g_pos
            w_neg[negative] = (powered_neg * (log_v_neg + k_neg) - k_neg) / q_neg
        else:
            transformed_neg = -log_v_neg / geometric
            z[negative] = transformed_neg
            w_pos[negative] = -transformed_neg * log_g_pos
            w_neg[negative] = log_v_neg * (log_v_neg / 2 + log_g_neg) / geometric

        if not np.isfinite(z).all() or not np.isfinite(w_pos).all() or not np.isfinite(w_neg).all():
            raise ValueError("Yeo-Johnson score construction overflowed for the requested la")
        fitted = design @ np.linalg.lstsq(design, z, rcond=None)[0]
        reduced_residual = z - fitted
        sse_reduced = float(reduced_residual @ reduced_residual)
        if sse_reduced <= 0:
            raise ValueError("The transformed response must have positive residual variance")
        if np.any(positive):
            scores[index, 0], _ = _score_core(z, design, w_pos, sse_reduced)
        if np.any(negative):
            scores[index, 1], _ = _score_core(z, design, w_neg, sse_reduced)
    return Result(Score=scores)
