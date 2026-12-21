"""Bayesian linear regression with a normal-gamma prior."""
import numpy as np
from scipy.special import gammaln
from scipy.stats import gamma as gamma_dist
from scipy.stats import invgamma, norm, t

from ._common import Result, integer


def _log_marginal(y, x, beta0, precision, tau0, n0, c):
    """Compute the log marginal likelihood used for variable-deletion odds."""
    n, p = x.shape
    xx = x.T @ x
    sign_xx, logdet_xx = np.linalg.slogdet(xx)
    prior_precision = np.linalg.solve(precision, np.eye(p))
    sign_prior, logdet_prior = np.linalg.slogdet(prior_precision)
    posterior_cov_precision = c * precision + xx
    sign_post, logdet_post_cov = np.linalg.slogdet(np.linalg.solve(
        posterior_cov_precision, np.eye(p)))
    if min(sign_xx, sign_prior, sign_post) <= 0 or n <= p:
        return np.nan
    beta_ols = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y - x @ beta_ols
    df = n - p
    s2 = float(residual @ residual / df)
    delta = beta_ols - beta0
    middle = prior_precision + np.linalg.solve(xx, np.eye(p))
    v1s12 = n0 / tau0 + df * s2 + float(delta @ np.linalg.solve(middle, delta))
    posterior_df = n0 + n - p
    log_c = (gammaln(0.5 * posterior_df) + 0.5 * n0 * np.log(n0 / tau0)
             - gammaln(0.5 * n0) - 0.5 * n * np.log(np.pi))
    return float(log_c + 0.5 * (logdet_post_cov - logdet_prior)
                 - 0.5 * posterior_df * np.log(v1s12))


def regressB(y, X, beta0, R, tau0, n0, *, intercept=True, bsb=None, c=1.0,
             stats=False, conflev=(0.95, 0.99)):
    """Estimate Bayesian regression parameters under a normal-gamma prior.

    The prior for coefficients is normal with mean ``beta0`` and precision
    ``tau0 * R``. The residual precision has a gamma prior. Rows containing
    nonfinite response or predictor values are removed before fitting.

    Parameters
    ----------
    y : array_like, shape (n,)
        Response values.
    X : array_like, shape (n, p) or (n, p-1)
        Predictor matrix. A constant column is added when ``intercept=True``.
    beta0 : array_like, shape (p,)
        Prior mean of the regression coefficients.
    R : array_like, shape (p, p)
        Positive definite prior information matrix.
    tau0 : float
        Prior mean precision, strictly positive.
    n0 : int
        Prior sample size.
    intercept : bool, default=True
        Add an intercept column to ``X``.
    bsb : array_like of int, optional
        Zero based rows, after invalid row removal, used for the fit.
        The default uses every valid row. An empty sequence uses only prior
        information.
    c : float, default=1
        Positive multiplier for prior information.
    stats : bool, default=False
        Include coefficient posterior p-values, credible intervals, posterior
        odds, and reduced-model probabilities.
    conflev : sequence of float, default=(0.95, 0.99)
        Credible interval levels returned when ``stats=True``.

    Returns
    -------
    Result
        Posterior parameters, coefficient covariance, residual diagnostics,
        and optional posterior summaries.
    """
    response = np.asarray(y, dtype=float).reshape(-1)
    predictors = np.asarray(X, dtype=float)
    if predictors.ndim == 1:
        predictors = predictors[:, None]
    if predictors.ndim != 2 or predictors.shape[0] != response.size:
        raise ValueError("X must be a matrix with one row per response")
    valid = np.isfinite(response) & np.isfinite(predictors).all(axis=1)
    response = response[valid]
    predictors = predictors[valid]
    if intercept:
        predictors = np.column_stack((np.ones(response.size), predictors))
    n, p = predictors.shape
    prior_mean = np.asarray(beta0, dtype=float).reshape(-1)
    prior_info = np.asarray(R, dtype=float)
    if prior_mean.shape != (p,) or prior_info.shape != (p, p):
        raise ValueError("beta0 and R dimensions must match the design matrix")
    if not np.isfinite(prior_mean).all() or not np.isfinite(prior_info).all():
        raise ValueError("beta0 and R must contain finite values")
    if not np.allclose(prior_info, prior_info.T, rtol=1e-10, atol=1e-12):
        raise ValueError("R must be symmetric")
    prior_info = (prior_info + prior_info.T) / 2
    try:
        np.linalg.cholesky(prior_info)
    except np.linalg.LinAlgError as exc:
        raise ValueError("R must be positive definite") from exc
    tau0 = float(tau0)
    c = float(c)
    n0 = float(n0)
    if not np.isfinite(tau0) or tau0 <= 0 or not np.isfinite(c) or c <= 0:
        raise ValueError("tau0 and c must be finite and positive")
    if not np.isfinite(n0) or n0 <= 0 or n0 != int(n0):
        raise ValueError("n0 must be a positive integer")

    if bsb is None:
        subset = np.arange(n, dtype=int)
    else:
        subset = np.asarray(bsb, dtype=int).reshape(-1)
        if subset.size and (np.any(subset < 0) or np.any(subset >= n)):
            raise ValueError("bsb indices must refer to valid rows using zero based indexing")
        if np.unique(subset).size != subset.size:
            raise ValueError("bsb indices must be unique")
    xs = predictors[subset]
    ys = response[subset]
    m = len(subset)

    correction = 1.0
    if 0 < m < n:
        z = norm.ppf(0.5 * (1 + m / n))
        correction = np.sqrt(max(0.0, 1 - 2 * (n / m) * z * norm.pdf(z)))
        if correction <= 0:
            raise ValueError("subset correction is not positive for the supplied sample size")
    xfit = xs / correction
    yfit = ys / correction
    precision = c * prior_info + xfit.T @ xfit
    try:
        posterior_precision_inverse = np.linalg.solve(precision, np.eye(p))
    except np.linalg.LinAlgError as exc:
        raise ValueError("posterior coefficient precision is singular") from exc
    beta = posterior_precision_inverse @ (c * prior_info @ prior_mean + xfit.T @ yfit)
    a1 = 0.5 * (c * n0 + m - p)
    if a1 <= 1:
        raise ValueError("posterior shape a1 must exceed 1 to report mean precision and variance")
    residual_fit = yfit - xfit @ beta
    b1 = 0.5 * (c * (n0 - p) / tau0 + residual_fit @ yfit
                - beta @ prior_info @ prior_mean + prior_mean @ prior_info @ prior_mean)
    if not np.isfinite(b1) or b1 <= 0:
        raise ValueError("posterior scale b1 must be positive")
    tau1 = a1 / b1
    sigma2 = b1 / (a1 - 1)
    covariance = posterior_precision_inverse / tau1

    residuals = np.full((n, 2), np.nan)
    residuals[:, 0] = response - predictors @ beta
    outside = np.setdiff1d(np.arange(n), subset, assume_unique=False)
    if outside.size:
        leverage = np.einsum("ij,jk,ik->i", predictors[outside],
                             posterior_precision_inverse, predictors[outside])
        zg = norm.ppf(0.5 * (1 + (n0 + m) / (n0 + n)))
        correction_global = np.sqrt(max(0.0, 1 - 2 * ((n0 + n) / (n0 + m))
                                        * zg * norm.pdf(zg)))
        if correction_global > 0:
            residuals[outside, 1] = (np.sqrt(tau1) * residuals[outside, 0]
                                     / np.sqrt(1 + leverage) / correction_global)

    output = Result(beta1=beta, a1=float(a1), b1=float(b1), tau1=float(tau1),
                    covbeta1=covariance, sigma21=float(sigma2), res=residuals,
                    bsb=subset.copy(), nvalid=n, correction=float(correction))
    if stats and m:
        conf = np.asarray(conflev, dtype=float).reshape(-1)
        if conf.size == 0 or np.any(~np.isfinite(conf)) or np.any((conf <= 0) | (conf >= 1)):
            raise ValueError("conflev values must lie in (0, 1)")
        dof = n0 + m - p
        if dof <= 0:
            raise ValueError("n0 + subset size must exceed the number of coefficients for stats")
        base_precision = c * prior_info + xs.T @ xs
        base_cov = np.linalg.solve(base_precision, np.eye(p))
        se = np.sqrt(np.maximum(0, np.diag(base_cov)) / abs(tau1))
        output.Bpval = 2 * t.cdf(-np.abs(beta) / se, dof)
        quantiles = t.ppf((1 + conf) / 2, dof)
        output.beta1HPD = np.column_stack([
            np.column_stack((beta - q * se, beta + q * se)) for q in quantiles
        ])
        tau_q = gamma_dist.ppf(np.r_[ (1-conf)/2, 1-(1-conf)/2 ], a1, scale=1/b1)
        sigma_q = invgamma.ppf(np.r_[ (1-conf)/2, 1-(1-conf)/2 ], a1, scale=b1)
        output.tau1HPD = np.column_stack((tau_q[:len(conf)], tau_q[len(conf):]))
        output.sigma21HPD = np.column_stack((sigma_q[:len(conf)], sigma_q[len(conf):]))
        odds = np.full(p, np.nan)
        if m >= p:
            log_full = _log_marginal(yfit, xfit, prior_mean, prior_info, tau0, n0, c)
            for j in range(p):
                keep = np.arange(p) != j
                if not np.any(keep):
                    continue
                log_reduced = _log_marginal(yfit, xfit[:, keep], prior_mean[keep],
                                            prior_info[np.ix_(keep, keep)], tau0, n0, c)
                if np.isfinite(log_full) and np.isfinite(log_reduced):
                    odds[j] = np.exp(np.clip(log_reduced-log_full, -700, 700))
        output.postodds = odds
        output.modelprob = odds / (1 + odds)
    return output
