"""Bootstrap changes in Mahalanobis distances under MCAR missingness."""
import numpy as np

from ._common import Result, integer
from .mahalFS import mahalFS
from .mdEM import mdEM
from .mdTEM import mdTEM
from .mdPartialMD import mdPartialMD
from .mdPartialMD2full import mdPartialMD2full


def mdMCARtest(Y, *, alpha=0.0, method="pri", nsimul=499, conflev=0.95,
               tol=1e-10, random_state=None):
    """Compare complete-case distances with distances fitted on all rows.

    A Gaussian model fitted to complete rows supplies the bootstrap null
    distribution. Each generated data set receives the observed missingness
    mask, then parameters are estimated by EM when ``alpha=0`` or trimmed EM
    otherwise. The four statistics summarize log distance ratios and
    distance differences. The function returns numeric results only.
    """
    data = np.asarray(Y, dtype=float)
    if (data.ndim != 2 or data.shape[0] == 0 or data.shape[1] == 0
            or np.isinf(data).any()):
        raise ValueError("Y must be a nonempty numeric matrix with NaNs for missing values")
    alpha = float(alpha)
    if not np.isfinite(alpha) or not 0 <= alpha <= 0.5:
        raise ValueError("alpha must lie in [0, 0.5]")
    nsimul = integer(nsimul, "nsimul")
    conflev = float(conflev)
    if not np.isfinite(conflev) or not 0 < conflev < 1:
        raise ValueError("conflev must lie in (0, 1)")
    tol = float(tol)
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")
    method = str(method)
    if method not in {"pri", "expScale", "zMap", "detMap", "chiMap", "betaMap"}:
        raise ValueError("method is not supported by the missing-data distance adjustment")

    n, p = data.shape
    mask_missing = np.isnan(data)
    complete_idx = ~np.any(mask_missing, axis=1)
    n_complete = int(complete_idx.sum())
    if n_complete < p + 2:
        raise ValueError("At least p + 2 complete rows are required")
    complete = data[complete_idx]
    mu_cc = np.mean(complete, axis=0)
    cov_cc = np.atleast_2d(np.cov(complete, rowvar=False))
    d2_cc = mahalFS(complete, mu_cc, cov_cc)
    d2_all, mu_hat, cov_hat = _fit_complete_distances(data, complete_idx, alpha, method, tol)
    observed = _statistics(d2_cc, d2_all)

    generator = (random_state if isinstance(random_state, np.random.Generator)
                 else np.random.default_rng(random_state))
    covariance_gen = _make_spd(cov_cc)
    chol_upper = np.linalg.cholesky(covariance_gen).T
    boot = np.full((nsimul, 4), np.nan)
    for b in range(nsimul):
        full = generator.standard_normal((n, p)) @ chol_upper + mu_cc
        sample = full.copy()
        sample[mask_missing] = np.nan

        complete_star = full[complete_idx]
        mu_star = np.mean(complete_star, axis=0)
        cov_star = np.atleast_2d(np.cov(complete_star, rowvar=False))
        d2_cc_star = mahalFS(complete_star, mu_star, cov_star)
        d2_all_star, _, _ = _fit_complete_distances(sample, complete_idx, alpha, method, tol)
        boot[b] = _statistics(d2_cc_star, d2_all_star)

    boot = boot[np.all(np.isfinite(boot), axis=1)]
    if boot.size == 0:
        raise ValueError("All bootstrap replicates failed")
    pvalue = (1 + np.sum(np.abs(boot) >= np.abs(observed), axis=0)) / (boot.shape[0] + 1)
    tail = (1 - conflev) / 2
    ci_boot = np.quantile(boot, [tail, 1 - tail], axis=0)
    return Result(pvalue=pvalue, Tobs=observed, Tboot=boot, alpha=alpha,
                  method=method, nComplete=n_complete, completeIdx=complete_idx,
                  d2_cc=d2_cc, d2_all=d2_all, ciBoot=ci_boot,
                  loc=mu_hat, cov=cov_hat)


def _fit_complete_distances(data, complete_idx, alpha, method, tol):
    p = data.shape[1]
    if alpha == 0:
        fit = mdEM(data)
    else:
        fit = mdTEM(data, alpha=alpha, method=method, tol=tol)
    partial, observed = mdPartialMD(data, fit.loc, fit.cov)
    full = mdPartialMD2full(partial, p, observed, method=method,
                            Y=data if method == "detMap" else None,
                            Sigma=fit.cov if method == "detMap" else None)
    return full[complete_idx], fit.loc, fit.cov


def _statistics(complete_case, all_data):
    epsilon = 1e-12
    d2_cc = np.maximum(complete_case, epsilon)
    d2_all = np.maximum(all_data, epsilon)
    log_ratio = np.log(d2_all / d2_cc)
    difference = d2_all - d2_cc
    return np.array([np.median(log_ratio), np.mean(log_ratio),
                     np.median(difference), np.mean(difference)])


def _make_spd(covariance):
    covariance = (covariance + covariance.T) / 2
    try:
        np.linalg.cholesky(covariance)
        return covariance
    except np.linalg.LinAlgError:
        pass
    ridge = 1e-8 * float(np.trace(covariance)) / covariance.shape[0]
    if not np.isfinite(ridge) or ridge <= 0:
        ridge = 1e-8
    for _ in range(8):
        regularized = covariance + ridge * np.eye(covariance.shape[0])
        try:
            np.linalg.cholesky(regularized)
            return regularized
        except np.linalg.LinAlgError:
            ridge *= 10
    raise ValueError("Unable to make the complete-case covariance positive definite")
