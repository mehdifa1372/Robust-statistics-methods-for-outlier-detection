"""Fit a regression model after transforming both response and fitted mean."""

import numpy as np
from scipy.optimize import least_squares
from scipy.special import boxcox
from scipy.stats import chi2, t as student_t

from ._common import Result
from ._transforms import forward_yj


def tBothSides(y, X, *, la=None, modelfun=None, beta0=None, la0=None,
               intercept=True, family="BoxCox", prolik=False,
               dispresults=False, max_iter=1000, tol=1e-7):
    """Estimate a transform-both-sides regression model.

    Fits ``T(y; la) = T(eta(X, beta); la) + error`` by nonlinear least
    squares, where ``eta`` is either a linear predictor or ``modelfun(beta,
    X)``. ``family`` may be ``"BoxCox"`` (positive response and fitted
    values) or ``"YJ"`` (Yeo-Johnson). If ``la`` is omitted, it is estimated
    jointly with the regression coefficients. Rows with nonfinite response
    or predictors are omitted from fitting and receive NaN fitted values in
    the returned observation-level arrays.

    ``prolik=True`` or a mapping requests a numerical profile log-likelihood
    over the supplied/default lambda range; the profile and interval are
    returned as arrays, without plotting.
    """
    response = np.asarray(y, dtype=float).reshape(-1)
    design = np.asarray(X, dtype=float)
    if design.ndim == 1:
        design = design[:, None]
    if design.ndim != 2 or design.shape[0] != response.size or design.shape[1] == 0:
        raise ValueError("X must be a nonempty matrix with one row per response")
    if not isinstance(intercept, (bool, np.bool_)):
        raise ValueError("intercept must be boolean")
    if modelfun is None and intercept:
        design = np.column_stack((np.ones(response.size), design))
    if family not in {"BoxCox", "YJ", "YeoJohnson"}:
        raise ValueError("family must be 'BoxCox' or 'YJ'")
    family = "YJ" if family == "YeoJohnson" else family
    valid = np.isfinite(response) & np.isfinite(design).all(axis=1)
    yfit, xfit = response[valid], design[valid]
    if yfit.size <= xfit.shape[1] or (family == "BoxCox" and np.any(yfit <= 0)):
        raise ValueError("Insufficient finite observations or nonpositive Box-Cox response")
    if modelfun is None and np.linalg.matrix_rank(xfit) < xfit.shape[1]:
        raise ValueError("The linear design matrix must have full column rank")
    initial_beta = (np.linalg.lstsq(xfit, yfit, rcond=None)[0] if beta0 is None
                    else np.asarray(beta0, dtype=float).reshape(-1))
    if not np.isfinite(initial_beta).all() or initial_beta.size == 0:
        raise ValueError("beta0 must contain finite initial coefficients")
    if modelfun is None and initial_beta.size != xfit.shape[1]:
        raise ValueError("beta0 length must match the linear model coefficients")
    if la is not None:
        la = float(la)
        if not np.isfinite(la):
            raise ValueError("la must be finite")
    elif la0 is not None:
        la0 = float(la0)
        if not np.isfinite(la0):
            raise ValueError("la0 must be finite")
    start_la = 1.0 if la0 is None else la0
    estimate_la = la is None
    initial = np.r_[initial_beta, start_la] if estimate_la else initial_beta

    # The geometric-mean factor is the pseudo-model normalization used by
    # Carroll and Ruppert's transform-both-sides likelihood.
    if family == "BoxCox":
        log_g = float(np.mean(np.log(yfit)))
    else:
        sign = np.where(yfit >= 0, 1.0, -1.0)
        log_g = float(np.mean(sign * np.log1p(np.abs(yfit))))

    def transform(values, lam):
        values = np.asarray(values, dtype=float)
        if family == "BoxCox":
            if np.any(values <= 0):
                raise ValueError("Box-Cox fitted values must be positive")
            if abs(lam) < 1e-8:
                return np.log(values)
            return boxcox(values, lam)
        return forward_yj(values, lam, lam)

    def predict(beta):
        fitted = xfit @ beta if modelfun is None else np.asarray(modelfun(beta, xfit), dtype=float).reshape(-1)
        if fitted.shape != yfit.shape or not np.isfinite(fitted).all():
            raise ValueError("modelfun must return one finite fitted value per observation")
        return fitted

    def residual(parameters, fixed_la=None):
        beta = parameters[:-1] if estimate_la and fixed_la is None else parameters
        lam = parameters[-1] if estimate_la and fixed_la is None else (la if fixed_la is None else fixed_la)
        fitted = predict(beta)
        if family == "BoxCox" and np.any(fitted <= 0):
            # A smooth, directional penalty guides the optimizer back into
            # the positive Box-Cox domain.
            return 1e3 + 1e3 * np.minimum(fitted, 0.0)
        return (transform(yfit, lam) - transform(fitted, lam)) * np.exp(-lam * log_g)

    fitted_result = least_squares(residual, initial, max_nfev=int(max_iter),
                                  xtol=tol, ftol=tol, gtol=tol)
    estimates = fitted_result.x
    beta_hat = estimates[:-1] if estimate_la else estimates
    lambda_hat = float(estimates[-1]) if estimate_la else float(la)
    residual_pseudo = residual(estimates)
    dof = yfit.size - estimates.size
    if dof <= 0:
        raise ValueError("There must be more retained observations than fitted parameters")
    sigma_pseudo2 = float(residual_pseudo @ residual_pseudo / dof)
    jac = fitted_result.jac
    information = jac.T @ jac
    covariance = sigma_pseudo2 * np.linalg.pinv(information)
    standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    tstats = np.divide(estimates, standard_errors, out=np.full_like(estimates, np.nan), where=standard_errors > 0)
    pvalues = 2.0 * student_t.sf(np.abs(tstats), dof)
    table = np.column_stack((estimates, standard_errors, tstats, pvalues))

    yhat_fit = predict(beta_hat)
    ytra_fit = transform(yfit, lambda_hat)
    yhattra_fit = transform(yhat_fit, lambda_hat)
    raw_resid = ytra_fit - yhattra_fit
    scale = float(np.sqrt(raw_resid @ raw_resid / dof))
    yhat = np.full(response.size, np.nan)
    ytra = np.full(response.size, np.nan)
    yhattra = np.full(response.size, np.nan)
    scaled_resid = np.full(response.size, np.nan)
    yhat[valid], ytra[valid], yhattra[valid] = yhat_fit, ytra_fit, yhattra_fit
    scaled_resid[valid] = raw_resid / scale if scale > 0 else np.nan
    names = [f"b{i + 1}" for i in range(beta_hat.size)] + (["lambda"] if estimate_la else [])
    result = Result(betaout=estimates.copy(), covB=covariance, Btable=table,
                    Btable_names=names, scale=scale, residuals=scaled_resid,
                    yhat=yhat, yhattra=yhattra, ytra=ytra,
                    lambda_=lambda_hat, beta=beta_hat.copy(),
                    n=int(yfit.size), dof=int(dof), success=bool(fitted_result.success),
                    message=fitted_result.message, class_name="tBothSides")
    result["class"] = "tBothSides"

    if prolik is not False and prolik is not None:
        if isinstance(prolik, dict):
            limits = np.asarray(prolik.get("xlim", [-2.0, 2.0]), dtype=float).reshape(-1)
            conflev = float(prolik.get("conflev", 0.95))
            if limits.size != 2 or not np.isfinite(limits).all() or limits[0] >= limits[1]:
                raise ValueError("prolik.xlim must contain increasing finite bounds")
        elif prolik is True:
            limits, conflev = np.array([-2.0, 2.0]), 0.95
        else:
            raise ValueError("prolik must be False, True, or a mapping")
        if not 0 < conflev < 1:
            raise ValueError("prolik.conflev must lie in (0, 1)")
        grid = np.linspace(limits[0], limits[1], 401)
        loglik = np.empty(grid.size)
        beta_start = beta_hat.copy()
        for i, lam in enumerate(grid):
            fit_lam = least_squares(lambda b: (transform(yfit, lam) - transform(predict(b), lam)) * np.exp(-lam * log_g),
                                    beta_start, max_nfev=int(max_iter), xtol=tol, ftol=tol, gtol=tol)
            beta_start = fit_lam.x
            ss = float(fit_lam.fun @ fit_lam.fun)
            loglik[i] = -0.5 * yfit.size * (np.log(max(ss / yfit.size, np.finfo(float).tiny)) + 1.0)
        cutoff = np.max(loglik) - chi2.ppf(conflev, 1) / 2
        inside = np.flatnonzero(loglik >= cutoff)
        interval = np.array([grid[inside[0]], grid[inside[-1]]]) if inside.size else np.array([np.nan, np.nan])
        result.update(profile=np.column_stack((grid, loglik)), profile_interval=interval,
                      profile_conflev=conflev)
    if dispresults:
        print("Estimate   Std. error   t statistic   p-value")
        for name, row in zip(names, table):
            print(f"{name:>8s} {row[0]:11.5g} {row[1]:12.5g} {row[2]:13.5g} {row[3]:10.5g}")
    return result
