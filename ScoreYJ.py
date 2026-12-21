"""Compute score tests for Yeo-Johnson transformed regression responses."""
import numpy as np

from ._common import Result


def ScoreYJ(y, X, *, la=(-1, -0.5, 0, 0.5, 1), Lik=False,
            tukey1df=False, intercept=True):
    """Evaluate the Yeo-Johnson score test over transformation values ``la``.

    Nonfinite observations are omitted. ``Score`` contains signed square
    roots of the score F statistics. Set ``Lik=True`` to return augmented
    model log-likelihoods, or ``tukey1df=True`` to include Tukey's one degree
    of freedom nonadditivity test.
    """
    response = np.asarray(y, dtype=float).reshape(-1)
    design = np.asarray(X, dtype=float)
    if design.ndim == 1:
        design = design[:, None]
    if design.ndim != 2 or design.shape[0] != response.size:
        raise ValueError("X must have one row per response observation")
    if not isinstance(intercept, (bool, np.bool_)):
        raise ValueError("intercept must be boolean")
    if not isinstance(Lik, (bool, np.bool_)) or not isinstance(tukey1df, (bool, np.bool_)):
        raise ValueError("Lik and tukey1df must be boolean")
    lambdas = np.asarray(la, dtype=float)
    if lambdas.ndim == 0:
        lambdas = lambdas.reshape(1)
    if lambdas.ndim != 1 or lambdas.size == 0 or not np.isfinite(lambdas).all():
        raise ValueError("la must be a nonempty vector of finite transformation values")

    valid = np.isfinite(response) & np.isfinite(design).all(axis=1)
    response, design = response[valid], design[valid]
    if response.size == 0:
        raise ValueError("No complete observations remain")
    if intercept:
        design = np.column_stack((np.ones(response.size), design))
    n, p = design.shape
    if n <= p + 1 or np.linalg.matrix_rank(design) != p:
        raise ValueError("X must have full column rank and leave positive residual degrees of freedom")

    log_g = float(np.mean(np.sign(response) * np.log1p(np.abs(response))))
    log1p_pos = np.log1p(response[response >= 0])
    log1p_neg = np.log1p(-response[response < 0])
    scores = np.empty(lambdas.size)
    scores_tukey = np.empty(lambdas.size) if tukey1df else None
    likelihood = np.empty(lambdas.size) if Lik else None
    geometric = np.exp(log_g)

    for index, lam in enumerate(lambdas):
        transformed, constructed = _transform_and_score_variable(
            response, log1p_pos, log1p_neg, log_g, geometric, float(lam))
        fitted = design @ np.linalg.lstsq(design, transformed, rcond=None)[0]
        residual = transformed - fitted
        sse_reduced = float(residual @ residual)
        score, sse_augmented = _score_core(transformed, design, constructed, sse_reduced)
        scores[index] = score
        if Lik:
            likelihood[index] = -n * np.log(sse_augmented / n)
        if tukey1df:
            mean_transformed = float(np.mean(transformed))
            if abs(mean_transformed) <= np.finfo(float).eps:
                raise ValueError("Tukey's one-df test is undefined when the transformed response mean is zero")
            tukey_variable = (fitted - mean_transformed) ** 2 / (2 * mean_transformed)
            scores_tukey[index], _ = _score_core(
                transformed, design, tukey_variable, sse_reduced)

    result = Result(Score=scores, Lik=likelihood if Lik else np.nan)
    if tukey1df:
        result.ScoreT = scores_tukey
    return result


def _transform_and_score_variable(y, log1p_pos, log1p_neg, log_g, geometric, lam):
    z = y.copy()
    w = y.copy()
    if abs(lam) > 1e-8:
        q = lam * np.exp((lam - 1) * log_g)
        powered = np.exp(lam * log1p_pos)
        z[y >= 0] = (powered - 1) / q
        k = 1 / lam + log_g
        w[y >= 0] = (powered * (log1p_pos - k) + k) / q
    else:
        z[y >= 0] = geometric * log1p_pos
        w[y >= 0] = z[y >= 0] * (log1p_pos / 2 - log_g)

    if abs(lam - 2) > 1e-8:
        two_minus = 2 - lam
        powered = np.exp(two_minus * log1p_neg)
        q_neg = two_minus * np.exp((lam - 1) * log_g)
        z[y < 0] = (1 - powered) / q_neg
        k = log_g - 1 / two_minus
        w[y < 0] = (powered * (log1p_neg + k) - k) / q_neg
    else:
        z[y < 0] = -log1p_neg / geometric
        w[y < 0] = log1p_neg * (log1p_neg / 2 + log_g) / geometric
    if not np.isfinite(z).all() or not np.isfinite(w).all():
        raise ValueError("Yeo-Johnson transformation overflowed for the requested la")
    return z, w


def _score_core(response, design, added, sse_reduced):
    augmented = np.column_stack((design, added))
    beta, _, rank, _ = np.linalg.lstsq(augmented, response, rcond=None)
    if rank != augmented.shape[1]:
        raise ValueError("The constructed regressor is collinear with the model")
    residual = response - augmented @ beta
    sse = float(residual @ residual)
    degrees = response.size - design.shape[1] - 1
    if degrees <= 0 or sse <= 0:
        raise ValueError("The augmented model must have positive residual variance and degrees of freedom")
    f_stat = max((sse_reduced - sse) / (sse / degrees), 0.0)
    return float(-np.sign(beta[-1]) * np.sqrt(f_stat)), sse
