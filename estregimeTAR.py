"""Fit an ordinary least-squares model for a threshold autoregressive regime."""
import numpy as np

from ._common import Result


def estregimeTAR(y, X):
    """Fit OLS with HC covariance, removing zero and redundant constant columns.

    ``y`` is the response vector and ``X`` contains the regressors for the
    selected regime. If multiple nonzero constant columns are present, the
    first is retained. Removed coefficients are returned as zero and their
    standard errors as NaN. A remaining rank deficiency is reported in
    ``rk_warning`` and produces NaN estimates.
    """
    response = np.asarray(y, dtype=float)
    if response.ndim == 2 and 1 in response.shape:
        response = response.reshape(-1)
    if response.ndim != 1 or response.size == 0:
        raise ValueError("y must be a nonempty vector")
    design = np.asarray(X, dtype=float)
    if design.ndim != 2 or design.shape[0] != response.size or design.shape[1] == 0:
        raise ValueError("X must be a nonempty matrix with the same number of rows as y")
    if not np.isfinite(response).all() or not np.isfinite(design).all():
        raise ValueError("y and X must contain only finite values")
    p_original = design.shape[1]

    constants = np.flatnonzero(np.ptp(design, axis=0) == 0)
    nonzero_constants = constants[design[0, constants] != 0]
    removed = set(constants.tolist())
    if nonzero_constants.size:
        removed.remove(int(nonzero_constants[0]))
    removed_zero = np.asarray(sorted(removed), dtype=int)
    keep = np.asarray([j for j in range(p_original) if j not in removed], dtype=int)
    Xfit = design[:, keep]
    n, k = Xfit.shape
    if n < k:
        raise ValueError(f"Need more observations than variables: n={n} and k={k}")
    if k == 0:
        raise ValueError("X has no usable columns after removing zero constants")

    total_ss = float(np.sum((response - response.mean()) ** 2))
    if np.linalg.matrix_rank(Xfit) < k:
        warning = "Warning: Matrix X is singular despite the adjustments; OLS estimation was skipped."
        beta = se = covar = yhat = residual = np.asarray(np.nan)
        rss, sigma2, r_squared = np.inf, np.nan, np.nan
    else:
        beta_fit = np.linalg.lstsq(Xfit, response, rcond=None)[0]
        yhat = Xfit @ beta_fit
        residual = response - yhat
        rss = float(residual @ residual)
        with np.errstate(divide="ignore", invalid="ignore"):
            sigma2 = float(np.divide(rss, n - k))
            r_squared = float(1 - np.divide(rss, total_ss))
            correction = np.divide(float(n), float(n - k))
        bread = np.linalg.solve(Xfit.T @ Xfit, np.eye(k))
        meat = Xfit.T @ (Xfit * (residual * residual * correction)[:, None])
        covar_fit = bread @ meat @ bread
        covar_fit = (covar_fit + covar_fit.T) / 2
        with np.errstate(invalid="ignore"):
            se_fit = np.sqrt(np.diag(covar_fit))
        beta = np.zeros(p_original)
        se = np.full(p_original, np.nan)
        beta[keep], se[keep] = beta_fit, se_fit
        covar = covar_fit
        yhat, residual = yhat.copy(), residual.copy()
        warning = ""

    return Result(beta=beta, se=se, covar=covar, sigma_2=sigma2, yhat=yhat,
                  res=residual, RSS=rss, TSS=total_ss, R_2=r_squared,
                  n=n, k=k, rmv_col=removed_zero + 1, rk_warning=warning)
