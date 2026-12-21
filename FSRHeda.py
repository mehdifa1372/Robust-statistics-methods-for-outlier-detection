"""Monitor residual, leverage, coefficient, and variance paths in robust regression."""

import numpy as np
from scipy.stats import chi2, kurtosis, skew, t as student_t

from ._common import Result
from .FSRHmdr import FSRHmdr


def FSRHeda(y, X, Z, bsb=None, *, init=None, h=None, nsamp=1000, lms=1,
            typeH="art", intercept=True, random_state=None, tstat="scal",
            conflev=(0.95, 0.99), maxiter=200, tol=1e-7):
    """Return exploratory diagnostics from a heteroskedastic forward search.

    The result contains per-observation standardized residuals, weighted
    leverage, variance weights, subset memberships, minimum deletion residuals,
    and the coefficient and variance-model paths, coefficient intervals,
    normality statistics, and Cook distances. Observation indices in
    ``rowIndex`` and ``bs`` refer to the supplied data and are zero-based.
    """
    path = FSRHmdr(
        y, X, Z, bsb=bsb, init=init, h=h, nsamp=nsamp, lms=lms,
        typeH=typeH, intercept=intercept, random_state=random_state,
        bsbsteps=None, maxiter=maxiter, tol=tol,
    )
    tstat = str(tstat).strip().lower()
    if tstat not in {"scal", "trad"}:
        raise ValueError("tstat must be 'scal' or 'trad'")
    levels = np.asarray(conflev, dtype=float).reshape(-1)
    if (levels.size == 0 or not np.isfinite(levels).all()
            or np.any(levels <= 0) or np.any(levels >= 1)):
        raise ValueError("conflev must contain values strictly between 0 and 1")
    response = np.asarray(y, dtype=float).reshape(-1)
    predictors = np.asarray(X, dtype=float)
    if predictors.ndim == 1:
        predictors = predictors[:, None]
    z_values = np.asarray(Z, dtype=float)
    if z_values.ndim == 2 and z_values.shape[0] == response.size:
        variance_design = z_values
    elif z_values.ndim == 1 and z_values.size == response.size:
        variance_design = z_values[:, None]
    else:
        variance_columns = z_values.reshape(-1).astype(int)
        variance_design = predictors[:, variance_columns]
    row_index = np.asarray(path.rowIndex, dtype=int)
    variance_design = variance_design[row_index]
    step_count = path.Bgls.shape[0]
    residuals = np.full((row_index.size, step_count), np.nan)
    leverage = np.full_like(residuals, np.nan)
    variance_weights = np.full_like(residuals, np.nan)
    variance = np.full_like(residuals, np.nan)
    max_residual = np.full((step_count, 3), np.nan)
    normality = np.full((step_count, 4), np.nan)
    cook = np.full((step_count, 3), np.nan)
    t_statistics = np.full((step_count, path.X.shape[1] + 1), np.nan)
    beta_intervals = np.full(
        (step_count, 2 * levels.size, path.X.shape[1]), np.nan
    )
    sigma2_intervals = np.full((step_count, 1 + 2 * levels.size), np.nan)
    s2_path = np.full((step_count, 4), np.nan)
    s2_path[:, :3] = path.S2
    mdr_path = np.full((max(step_count - 1, 0), 3), np.nan)
    mdr_path[:, 0] = path.mdr[:, 0]
    coefficient_count = path.X.shape[1]

    for column in range(step_count):
        beta = path.Bgls[column, 1:]
        gamma = path.Hetero[column, 1:]
        sigma2 = float(path.S2[column, 1])
        if (not np.isfinite(beta).all() or not np.isfinite(gamma).all()
                or not np.isfinite(sigma2) or sigma2 <= 0):
            continue
        if path.typeH == "art":
            omega = 1.0 + np.exp(np.clip(
                gamma[0] + variance_design @ gamma[1:], -8, 8
            ))
        else:
            omega = np.exp(np.clip(variance_design @ gamma[1:], -20, 20))
        root_weight = 1.0 / np.sqrt(omega)
        weighted_design = path.X * root_weight[:, None]
        residuals[:, column] = (
            path.y - path.X @ beta
        ) / np.sqrt(sigma2 * omega)
        variance_weights[:, column] = root_weight
        variance[:, column] = sigma2 * omega
        members = np.flatnonzero(np.isfinite(path.BB[:, column]))
        if members.size == 0:
            continue
        subset_design = weighted_design[members]
        gram_inverse = np.linalg.pinv(subset_design.T @ subset_design, hermitian=True)
        leverage[:, column] = np.einsum(
            "ij,jk,ik->i", weighted_design, gram_inverse, weighted_design
        )
        subset_size = members.size
        degrees = max(subset_size - coefficient_count, 1)
        truncation_var = _central_truncation_variance(subset_size / row_index.size)
        sigma2_scaled = sigma2 / truncation_var
        s2_path[column, 3] = sigma2_scaled
        scale_for_inference = sigma2_scaled if tstat == "scal" else sigma2
        covariance = scale_for_inference * gram_inverse
        standard_error = np.sqrt(np.maximum(np.diag(covariance), 0.0))
        t_statistics[column, 0] = path.Bgls[column, 0]
        t_statistics[column, 1:] = np.divide(
            beta, standard_error, out=np.full_like(beta, np.nan),
            where=standard_error > 0,
        )
        for level_index, level in enumerate(levels):
            critical_t = student_t.ppf((1 + level) / 2, degrees)
            interval = np.column_stack((
                beta - critical_t * standard_error,
                beta + critical_t * standard_error,
            ))
            beta_intervals[column, 2 * level_index:2 * level_index + 2, :] = interval.T
            critical_low = chi2.ppf((1 - level) / 2, degrees)
            critical_high = chi2.ppf((1 + level) / 2, degrees)
            sigma2_intervals[column, 1 + 2 * level_index] = (
                degrees * sigma2_scaled / critical_high
            )
            sigma2_intervals[column, 2 + 2 * level_index] = (
                degrees * sigma2_scaled / critical_low
            )
        sigma2_intervals[column, 0] = path.S2[column, 0]

        standardized = residuals[:, column]
        hdiag = np.clip(leverage[:, column], 0.0, 1.0 - np.finfo(float).eps)
        studentized = standardized / np.sqrt(1.0 - hdiag)
        max_residual[column, 0] = path.Bgls[column, 0]
        max_residual[column, 1] = np.max(np.abs(studentized))
        max_residual[column, 2] = np.sort(np.abs(studentized))[subset_size - 1]
        subset_residual = standardized[members]
        sample_skew = float(skew(subset_residual, bias=False)) if subset_size > 2 else 0.0
        sample_kurtosis = float(kurtosis(subset_residual, fisher=False, bias=False)) if subset_size > 3 else 3.0
        skew_stat = subset_size * sample_skew**2 / 6
        kurt_stat = subset_size * (sample_kurtosis - 3)**2 / 24
        normality[column] = [path.Bgls[column, 0], skew_stat, kurt_stat,
                             skew_stat + kurt_stat]
        cook[column, 0] = path.Bgls[column, 0]
        cook[column, 1] = np.max(standardized**2 * hdiag /
                                 (coefficient_count * (1 - hdiag) ** 2))
        cook[column, 2] = np.max(standardized**2 * hdiag /
                                 (coefficient_count * (1 - hdiag)))
        if column < mdr_path.shape[0]:
            outside = np.setdiff1d(np.arange(row_index.size), members)
            if outside.size:
                deleted = standardized[outside] / np.sqrt(1 + hdiag[outside])
                minimum = int(np.argmin(np.abs(deleted)))
                mdr_path[column, 1] = deleted[minimum]
                ordered = np.sort(np.abs(standardized / np.sqrt(1 + hdiag)))
                mdr_path[column, 2] = ordered[min(subset_size, ordered.size - 1)]

    result = Result(
        RES=residuals, LEV=leverage, WEI=variance_weights,
        variance=variance, mdr=mdr_path, msr=max_residual,
        nor=normality, coo=cook, Tgls=t_statistics, Un=path.Un, BB=path.BB,
        Bgls=path.Bgls, Hetero=path.Hetero, S2=s2_path,
        betaINT=beta_intervals, sigma2INT=sigma2_intervals,
        conflev=levels, tstat=tstat,
        typeH=path.typeH, bs=path.bs, rowIndex=row_index,
        y=path.y, X=path.X, Z=variance_design,
        class_name="FSRHeda", class_="FSRHeda",
    )
    result["class"] = "FSRHeda"
    return result


def _central_truncation_variance(proportion):
    """Variance of a standard normal truncated to its central proportion."""
    if proportion >= 1:
        return 1.0
    from scipy.stats import norm

    cutoff = norm.ppf((1 + proportion) / 2)
    central = max(2 * norm.cdf(cutoff) - 1, np.finfo(float).tiny)
    density = np.exp(-0.5 * cutoff**2) / np.sqrt(2 * np.pi)
    return max(1 - 2 * cutoff * density / central, np.finfo(float).tiny)
