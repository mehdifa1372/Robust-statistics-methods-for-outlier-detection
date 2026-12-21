"""Estimate a Hodrick-Prescott trend with missing or selected observations."""
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from scipy.stats import norm

from ._common import Result


def hpfilterFS(y, *, bsb=None, X=None, fitonly=False, conflev=0.99,
               lam=None, s=4, predint=None, sigma2_eps="MLaug",
               ig_a0=None, ig_b0=None, random_state=None):
    """Fit a smooth trend to a series, allowing missing and excluded rows.

    ``bsb`` contains zero-based observation indices used in the fit; by
    default all finite observations are used. ``lam`` is the trend smoothing
    parameter, defaulting to ``1600 * (s / 4)**4``. Optional regressors ``X``
    are fitted jointly with the trend only when ``fitonly=True``. Inference
    and prediction intervals are available for trend-only fits.
    """
    values = np.asarray(y, dtype=float).reshape(-1)
    T = values.size
    if T < 3 or np.isinf(values).any():
        raise ValueError("y must contain at least three values and no infinities")
    if not isinstance(fitonly, (bool, np.bool_)):
        raise ValueError("fitonly must be boolean")
    if not np.isscalar(conflev) or not np.isfinite(conflev) or not 0 < conflev < 1:
        raise ValueError("conflev must lie in (0, 1)")
    if lam is None:
        if not np.isscalar(s) or not np.isfinite(s) or s <= 0:
            raise ValueError("s must be positive and finite when lam is omitted")
        lam = 1600 * (float(s) / 4) ** 4
    if not np.isscalar(lam) or not np.isfinite(lam) or lam <= 0:
        raise ValueError("lam must be positive and finite")
    lam = float(lam)

    if X is None:
        regressors = np.empty((T, 0))
    else:
        regressors = np.asarray(X, dtype=float)
        if regressors.ndim == 1:
            regressors = regressors[:, None]
        if (regressors.ndim != 2 or regressors.shape[0] != T
                or not np.isfinite(regressors).all()):
            raise ValueError("X must be a finite matrix with one row per observation")
    q = regressors.shape[1]
    if q and not fitonly:
        raise ValueError("Joint regressors are supported only when fitonly=True")
    if fitonly and predint not in (None, ""):
        raise ValueError("predint must be empty when fitonly=True")

    if bsb is None or np.asarray(bsb).size == 0:
        selected = np.flatnonzero(np.isfinite(values))
    else:
        raw = np.asarray(bsb, dtype=float).reshape(-1)
        if not np.isfinite(raw).all() or np.any(raw != np.floor(raw)):
            raise ValueError("bsb must contain finite integer indices")
        selected = np.unique(raw.astype(np.intp))
        if np.any(selected < 0) or np.any(selected >= T):
            raise ValueError("bsb indices must be in the zero-based range [0, T)")
        if np.any(~np.isfinite(values[selected])):
            raise ValueError("All selected response values must be finite")
    n_selected = selected.size
    if fitonly:
        if n_selected < q + 2:
            raise ValueError("At least q + 2 selected observations are required in fitonly mode")
    elif n_selected < 3:
        raise ValueError("At least three selected observations are required for inference")

    time = np.arange(T, dtype=float)
    identifiability = np.column_stack((np.ones(n_selected), time[selected], regressors[selected]))
    if np.linalg.matrix_rank(identifiability) < q + 2:
        raise ValueError("X must be identifiable apart from the trend's constant and linear components")

    D = diags([np.ones(T - 2), -2 * np.ones(T - 2), np.ones(T - 2)],
              [0, 1, 2], shape=(T - 2, T), format="csc")
    penalty_matrix = D.T @ D
    weights = np.zeros(T)
    weights[selected] = 1
    W = diags(weights, format="csc")
    A = (W + lam * penalty_matrix).tocsc()
    factor = splu(A)
    Wy = np.zeros(T)
    Wy[selected] = values[selected]
    Ainv_Wy = factor.solve(Wy)

    if q:
        WX = np.zeros((T, q))
        WX[selected] = regressors[selected]
        Ainv_WX = factor.solve(WX)
        reduced_y = values[selected] - Ainv_Wy[selected]
        reduced_X = regressors[selected] - Ainv_WX[selected]
        gram = regressors[selected].T @ reduced_X
        gram = (gram + gram.T) / 2
        rhs = regressors[selected].T @ reduced_y
        try:
            beta = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Joint regression coefficients are not identifiable") from exc
        trend = Ainv_Wy - Ainv_WX @ beta
    else:
        beta = np.empty(0)
        trend = Ainv_Wy

    fitted = trend + regressors @ beta
    residuals = values - fitted
    residual_selected = values[selected] - fitted[selected]
    rss = float(residual_selected @ residual_selected)
    Dtrend = D @ trend
    penalty = float(lam * (Dtrend @ Dtrend))
    objective = rss + penalty

    sigma_ml = sigma_jef = sigma_ig = sigma_df = None
    pred_var = pi_low = pi_high = None
    if not fitonly:
        K = n_selected + (T - 2)
        sigma_ml = objective / K
        sigma_jef = objective / (K + 2)
        a0 = 1e-3 if ig_a0 is None else float(ig_a0)
        b0 = (1e-3 * float(np.var(values[selected], ddof=1))
              if ig_b0 is None else float(ig_b0))
        if not np.isfinite(a0) or not np.isfinite(b0) or a0 < 0 or b0 < 0:
            raise ValueError("ig_a0 and ig_b0 must be finite nonnegative scalars")
        sigma_ig = (b0 + 0.5 * objective) / (a0 + 1 + 0.5 * K)
        generator = (random_state if isinstance(random_state, np.random.Generator)
                     else np.random.default_rng(random_state))
        df_smoother = _hutchinson_trace(factor, weights, generator, 50)
        sigma_df = rss / (n_selected - df_smoother) if n_selected > df_smoother else np.nan

        chosen_sigma = _select_sigma(sigma2_eps, sigma_ml, sigma_jef, sigma_ig, sigma_df)
        if predint not in (None, ""):
            predint = str(predint)
            if predint == "all":
                prediction_indices = np.arange(T)
            elif predint == "nobsb":
                prediction_indices = np.setdiff1d(np.arange(T), selected, assume_unique=True)
            else:
                raise ValueError("predint must be 'all', 'nobsb', or None")
            trend_variance = _inverse_diagonal(factor, T, prediction_indices)
            pred_var = np.full(T, np.nan)
            pred_var[prediction_indices] = chosen_sigma * (trend_variance + 1)
            zcrit = norm.ppf((1 + conflev) / 2)
            pi_low = np.full(T, np.nan)
            pi_high = np.full(T, np.nan)
            pi_low[prediction_indices] = trend[prediction_indices] - zcrit * np.sqrt(pred_var[prediction_indices])
            pi_high[prediction_indices] = trend[prediction_indices] + zcrit * np.sqrt(pred_var[prediction_indices])

    return Result(mhat=np.asarray(trend), beta=np.asarray(beta), yhat=np.asarray(fitted),
                  residuals=residuals, bsb=selected, lambda_=lam, rss=rss,
                  penalty=penalty, objective=objective, fitonly=bool(fitonly),
                  sigma2_ML=sigma_ml, sigma2_Jef=sigma_jef, sigma2_IG=sigma_ig,
                  sigma2_dfREML=sigma_df, predVar=pred_var,
                  PI_low=pi_low, PI_high=pi_high)


def _select_sigma(option, sigma_ml, sigma_jef, sigma_ig, sigma_df):
    if isinstance(option, str):
        estimates = {"MLaug": sigma_ml, "MAPjef": sigma_jef,
                     "MAPig": sigma_ig, "dfREML": sigma_df}
        if option not in estimates:
            raise ValueError("sigma2_eps must be MLaug, MAPjef, MAPig, dfREML, or a positive scalar")
        value = estimates[option]
        if value is None or not np.isfinite(value) or value <= 0:
            raise ValueError(f"The selected {option} variance estimate is not positive and finite")
        return float(value)
    if not np.isscalar(option) or not np.isfinite(option) or option <= 0:
        raise ValueError("sigma2_eps must be MLaug, MAPjef, MAPig, dfREML, or a positive scalar")
    return float(option)


def _hutchinson_trace(factor, weights, rng, niter):
    total = 0.0
    for _ in range(niter):
        probe = rng.choice(np.array([-1.0, 1.0]), size=weights.size)
        total += float(probe @ factor.solve(weights * probe))
    return total / niter


def _inverse_diagonal(factor, size, indices, block_size=256):
    diagonal = np.empty(indices.size)
    for start in range(0, indices.size, block_size):
        block = indices[start:start + block_size]
        rhs = np.zeros((size, block.size))
        rhs[block, np.arange(block.size)] = 1
        solved = factor.solve(rhs)
        diagonal[start:start + block.size] = solved[block, np.arange(block.size)]
    return diagonal
