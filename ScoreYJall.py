"""Compute global and two-sided Yeo–Johnson regression score tests."""
import numpy as np

from ._common import Result
from .ScoreYJmle import ScoreYJmle
from .ScoreYJ import _score_core, _transform_and_score_variable


def ScoreYJall(y, X, *, la=(-1, -0.5, 0, 0.5, 1), intercept=True,
               scoremle=False, maxiter=500, mle_bounds=(-5.0, 5.0)):
    """Compute four score tests for a shared Yeo–Johnson parameter.

    The output columns are the global signed score, positive-side signed
    score, negative-side signed score, and joint two-sided F statistic.
    Incomplete rows are omitted. With ``scoremle=True``, a fifth column gives
    the likelihood ratio F statistic comparing each shared-parameter model
    with an optimized pair of positive/negative parameters. The paired
    optimizer uses the explicit finite bounds ``mle_bounds``.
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
        raise ValueError("X must have one row per response value")
    if not isinstance(intercept, (bool, np.bool_)) or not isinstance(scoremle, (bool, np.bool_)):
        raise ValueError("intercept and scoremle must be boolean")
    lambdas = np.asarray(la, dtype=float)
    if lambdas.ndim == 0:
        lambdas = lambdas.reshape(1)
    if lambdas.ndim != 1 or lambdas.size == 0 or not np.isfinite(lambdas).all():
        raise ValueError("la must be a nonempty vector of finite parameters")
    bounds = np.asarray(mle_bounds, dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
        raise ValueError("mle_bounds must be a finite increasing pair")
    if isinstance(maxiter, (bool, np.bool_)) or int(maxiter) != maxiter or maxiter < 1:
        raise ValueError("maxiter must be a positive integer")

    valid = np.isfinite(response) & np.isfinite(design).all(axis=1)
    response, design = response[valid], design[valid]
    if intercept:
        design = np.column_stack((np.ones(response.size), design))
    n, p = design.shape
    both_sides = np.any(response >= 0) and np.any(response < 0)
    needed_df = p + (2 if both_sides else 1)
    if n <= needed_df or np.linalg.matrix_rank(design) != p:
        raise ValueError("X must have full rank and leave positive residual degrees of freedom")

    positive = response >= 0
    negative = ~positive
    log_pos = np.log1p(response[positive])
    log_neg = np.log1p(-response[negative])
    log_g_pos = float(log_pos.sum() / n)
    log_g_neg = float(-log_neg.sum() / n)
    log_g = log_g_pos + log_g_neg
    geometric = np.exp(log_g)
    score = np.full((lambdas.size, 5 if scoremle else 4), np.nan)

    mle_fit = None
    if scoremle:
        mle_fit = ScoreYJmle(response, design, la=lambdas, intercept=False,
                             mle_bounds=bounds, maxiter=maxiter)

    for i, lam in enumerate(lambdas):
        z, w = _transform_and_score_variable(response, log_pos, log_neg,
                                             log_g, geometric, float(lam))
        residual = z - design @ np.linalg.lstsq(design, z, rcond=None)[0]
        sse_reduced = float(residual @ residual)
        if sse_reduced <= 0:
            raise ValueError("Transformed response must have positive residual variance")
        score[i, 0], _ = _score_core(z, design, w, sse_reduced)

        w_pos = np.empty(n)
        w_neg = np.empty(n)
        if abs(lam) > 1e-8:
            powered_pos = np.exp(lam * log_pos)
            q_pos = lam * np.exp((lam - 1) * log_g)
            z_pos = (powered_pos - 1) / q_pos
            k_pos = 1 / lam + log_g_pos
            w_pos[positive] = (powered_pos * (log_pos - k_pos) + k_pos) / q_pos
            w_neg[positive] = -z_pos * log_g_neg
        else:
            z_pos = geometric * log_pos
            w_pos[positive] = z_pos * (log_pos / 2 - log_g_pos)
            w_neg[positive] = -z_pos * log_g_neg
        if abs(lam - 2) > 1e-8:
            power_neg = 2 - lam
            powered_neg = np.exp(power_neg * log_neg)
            q_neg = power_neg * np.exp((lam - 1) * log_g)
            z_neg = (1 - powered_neg) / q_neg
            k_neg = log_g_neg - 1 / power_neg
            w_pos[negative] = -z_neg * log_g_pos
            w_neg[negative] = (powered_neg * (log_neg + k_neg) - k_neg) / q_neg
        else:
            z_neg = -log_neg / geometric
            w_pos[negative] = -z_neg * log_g_pos
            w_neg[negative] = log_neg * (log_neg / 2 + log_g_neg) / geometric

        if np.any(positive):
            score[i, 1], _ = _score_core(z, design, w_pos, sse_reduced)
        if np.any(negative):
            score[i, 2], _ = _score_core(z, design, w_neg, sse_reduced)
        if both_sides:
            augmented = np.column_stack((design, w_pos, w_neg))
            beta, _, rank, _ = np.linalg.lstsq(augmented, z, rcond=None)
            if rank < augmented.shape[1]:
                raise ValueError("Positive and negative constructed variables are collinear")
            res_full = z - augmented @ beta
            sse_full = float(res_full @ res_full)
            if sse_full <= 0:
                raise ValueError("Joint augmented model has zero residual variance")
            score[i, 3] = max((sse_reduced - sse_full) / 2, 0) / (sse_full / (n - p - 2))
        else:
            side_score = score[i, 1] if np.any(positive) else score[i, 2]
            score[i, 3] = side_score**2
    if scoremle:
        score[:, 4] = mle_fit.Score

    result = Result(Score=score)
    if scoremle:
        result.laMLE = mle_fit.laMLE
        result.mle_converged = mle_fit.converged
        result.mle_message = mle_fit.message
        result.mle_bounds = tuple(bounds)
    return result
