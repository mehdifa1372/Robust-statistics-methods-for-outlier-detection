"""Likelihood ratio tests for separate positive and negative YJ powers."""
import numpy as np
from scipy.optimize import minimize

from ._common import Result
from ._transforms import transform


def ScoreYJmle(y, X, *, la=(-1, -0.5, 0, 0.5, 1), intercept=True,
               sse_reduced_model=None, mle_bounds=(-5.0, 5.0), maxiter=500):
    """Compare each shared Yeo–Johnson power with an optimized parameter pair.

    Returns an F statistic for the two additional powers at each ``la`` and
    the fitted ``[lambda_positive, lambda_negative]`` pair. Incomplete rows
    are omitted. The profile likelihood is optimized over the explicit finite
    ``mle_bounds`` interval (default [-5, 5]).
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
    valid = np.isfinite(response) & np.isfinite(design).all(axis=1)
    response, design = response[valid], design[valid]
    if intercept:
        design = np.column_stack((np.ones(response.size), design))
    if not isinstance(intercept, (bool, np.bool_)):
        raise ValueError("intercept must be boolean")
    n, p = design.shape
    if n <= p + 2 or np.linalg.matrix_rank(design) < p:
        raise ValueError("X must have full rank and leave positive residual degrees of freedom")
    if not np.any(response >= 0) or not np.any(response < 0):
        raise ValueError("Separate positive and negative powers require observations on both sides of zero")
    lambdas = np.asarray(la, dtype=float)
    if lambdas.ndim == 0:
        lambdas = lambdas.reshape(1)
    if lambdas.ndim != 1 or not lambdas.size or not np.isfinite(lambdas).all():
        raise ValueError("la must be a nonempty vector of finite shared powers")
    bounds = np.asarray(mle_bounds, dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
        raise ValueError("mle_bounds must be a finite increasing pair")
    if isinstance(maxiter, (bool, np.bool_)) or not np.isscalar(maxiter) or int(maxiter) != maxiter or maxiter < 1:
        raise ValueError("maxiter must be a positive integer")

    def residual_sse(z):
        residual = z - design @ np.linalg.lstsq(design, z, rcond=None)[0]
        return float(residual @ residual)

    def objective(pair):
        z = transform(response, None, pair, "YJpn", Jacobian=True)
        sse = residual_sse(z)
        return n * np.log(sse / n) if sse > 0 and np.isfinite(sse) else np.inf

    opt = minimize(objective, np.zeros(2), method="L-BFGS-B",
                   bounds=[tuple(bounds), tuple(bounds)],
                   options={"maxiter": int(maxiter), "ftol": 1e-10})
    if not np.isfinite(opt.fun):
        raise RuntimeError("Paired Yeo–Johnson likelihood optimization failed")
    mle = np.asarray(opt.x, dtype=float)
    transformed_mle = transform(response, None, mle, "YJpn", Jacobian=True)
    sse_mle = residual_sse(transformed_mle)
    if sse_mle <= 0 or not np.isfinite(sse_mle):
        raise ValueError("Optimized transformed response has invalid residual variance")

    if sse_reduced_model is None:
        reduced_sse = np.empty(lambdas.size)
        for i, lam in enumerate(lambdas):
            transformed = transform(response, None, float(lam), "YJ", Jacobian=True)
            reduced_sse[i] = residual_sse(transformed)
    else:
        reduced_sse = np.asarray(sse_reduced_model, dtype=float).reshape(-1)
        if reduced_sse.shape != lambdas.shape or not np.isfinite(reduced_sse).all() or np.any(reduced_sse <= 0):
            raise ValueError("sse_reduced_model must contain one positive finite value per la")
    statistic = np.maximum((reduced_sse - sse_mle) / 2, 0) / (sse_mle / (n - p - 2))
    return Result(Score=statistic, laMLE=mle, sseMLE=sse_mle,
                  converged=bool(opt.success), message=str(opt.message),
                  mle_bounds=tuple(bounds))
