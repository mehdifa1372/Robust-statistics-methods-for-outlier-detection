"""Compute score tests for Box-Cox transformed regression responses."""
import numpy as np

from ._common import Result
from .ScoreYJ import _score_core


def Score(y, X, *, la=(-1, -0.5, 0, 0.5, 1), Lik=False, intercept=True):
    """Evaluate the Box-Cox score test for each requested power.

    Incomplete observations are omitted. The score is a signed one degree of
    freedom statistic; ``Lik=True`` also returns the augmented-model
    likelihood values used by FSDA. An intercept is added by default.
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
    if not isinstance(intercept, (bool, np.bool_)) or not isinstance(Lik, (bool, np.bool_)):
        raise ValueError("intercept and Lik must be boolean")
    lambdas = np.asarray(la, dtype=float)
    if lambdas.ndim == 0:
        lambdas = lambdas.reshape(1)
    if lambdas.ndim != 1 or not lambdas.size or not np.isfinite(lambdas).all():
        raise ValueError("la must be a nonempty vector of finite values")

    valid = np.isfinite(response) & np.isfinite(design).all(axis=1)
    response, design = response[valid], design[valid]
    if np.any(response <= 0):
        raise ValueError("Box-Cox score tests require strictly positive responses")
    if intercept:
        design = np.column_stack((np.ones(response.size), design))
    n, p = design.shape
    if n <= p + 1 or np.linalg.matrix_rank(design) != p:
        raise ValueError("X must have full column rank and leave positive residual degrees of freedom")

    log_y = np.log(response)
    log_g = float(np.mean(log_y))
    geometric = np.exp(log_g)
    scores = np.empty(lambdas.size)
    likelihood = np.empty(lambdas.size) if Lik else None
    for index, lam in enumerate(lambdas):
        if abs(lam) < 1e-8:
            transformed = geometric * log_y
            constructed = transformed * (log_y / 2 - log_g)
        else:
            scaled_power = np.exp(lam * log_y)
            denominator = lam * np.exp((lam - 1) * log_g)
            transformed = (scaled_power - 1) / denominator
            constructed = (
                scaled_power * log_y - (scaled_power - 1) * (1 / lam + log_g)
            ) / denominator
        if not np.isfinite(transformed).all() or not np.isfinite(constructed).all():
            raise ValueError("Box-Cox score construction overflowed for the requested la")
        fitted = design @ np.linalg.lstsq(design, transformed, rcond=None)[0]
        residual = transformed - fitted
        reduced_sse = float(residual @ residual)
        score, augmented_sse = _score_core(transformed, design, constructed, reduced_sse)
        scores[index] = score
        if Lik:
            likelihood[index] = -n * np.log(augmented_sse / n)
    return Result(Score=scores, Lik=likelihood if Lik else np.nan)
