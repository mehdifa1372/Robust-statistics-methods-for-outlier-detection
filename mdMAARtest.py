"""Diagnostic tests for missing-at-random restrictions."""

import warnings
import numpy as np
from scipy.special import expit, ndtri
from scipy.stats import chi2, f as f_distribution, rankdata, truncnorm

from ._common import Result, integer, probability
from .mdEM import mdEM
from .mdImputeStochastic import mdImputeStochastic


def mdMAARtest(Y, *, method="ccm", alpha=0.05, ridge=1e-8, msg=False,
               plots=False, variable_names=None, imputed=None,
               nimputations=10, maxiter=100, tol=1e-5,
               random_state=None, niterMCMC=2000, nburnMCMC=500,
               thinMCMC=1, pluginthreshold=100, savesamples=False):
    """Diagnose restrictions implied by missing always-at-random (MAAR).

    ``method="ccm"`` compares each partially observed variable's conditional
    mean across the missingness groups of every other partially observed
    variable, controlling for fully observed variables. The nested-model F
    tests use a Bonferroni adjustment over the off-diagonal comparisons.

    ``method="dtmm"`` directly tests the missingness mechanism by logistic
    regression, pooling likelihood-ratio deviances across imputations with
    Meng–Rubin's D_L procedure. Completed data can be supplied through
    ``imputed`` or generated from an EM fit. ``method="cop"`` uses a
    Gaussian-copula Gibbs sampler and summarizes posterior correlations
    between incomplete variables and their missingness indicators. ``plots`` and
    ``msg`` are accepted for call compatibility, but only numeric results
    are returned. Missing values must be represented by NaN.
    """
    del msg, plots
    method = str(method).lower()
    if method not in {"ccm", "dtmm", "cop"}:
        raise ValueError("method must be 'ccm', 'dtmm', or 'cop'")
    data = np.asarray(Y, dtype=float)
    if data.ndim != 2 or data.shape[0] < 5 or data.shape[1] < 2 or np.isinf(data).any():
        raise ValueError("Y must be a numeric matrix with at least five rows and two columns; use NaN for missing values")
    n, p = data.shape
    alpha = probability(alpha, "alpha")
    ridge = float(ridge)
    if not np.isfinite(ridge) or ridge < 0:
        raise ValueError("ridge must be finite and nonnegative")
    missing = np.isnan(data)
    missing_variables = np.flatnonzero(missing.any(axis=0))
    full_variables = np.flatnonzero(~missing.any(axis=0))
    q = missing_variables.size
    if q == 0:
        raise ValueError("Y contains no missing values")
    for j in range(p):
        observed_values = data[~missing[:, j], j]
        if np.unique(observed_values).size < 2:
            raise ValueError(f"Variable {j} is constant among its observed values")
    if variable_names is None:
        variable_names = [f"Y{j + 1}" for j in range(p)]
    else:
        variable_names = list(variable_names)
        if len(variable_names) != p:
            raise ValueError("variable_names must contain one name per column of Y")

    indicators = missing[:, missing_variables].astype(float)
    names_missing = [variable_names[j] for j in missing_variables]
    if method == "cop":
        niterMCMC = integer(niterMCMC, "niterMCMC", minimum=2)
        nburnMCMC = integer(nburnMCMC, "nburnMCMC", minimum=0)
        thinMCMC = integer(thinMCMC, "thinMCMC", minimum=1)
        pluginthreshold = integer(pluginthreshold, "pluginthreshold", minimum=2)
        if nburnMCMC >= niterMCMC:
            raise ValueError("nburnMCMC must be smaller than niterMCMC")
        if not isinstance(savesamples, (bool, np.bool_)):
            raise ValueError("savesamples must be boolean")
        cop = _copula_test(data, missing_variables, full_variables, alpha,
                           ridge, niterMCMC, nburnMCMC, thinMCMC,
                           pluginthreshold, bool(savesamples), random_state)
        result = Result(method=method, reject=cop.reject,
                        whichReject=cop.whichReject, pvalue=cop.pvalue,
                        stat=cop.stat, CI=cop.CI,
                        posteriorMean=cop.posteriorMean,
                        posteriorMedian=cop.posteriorMedian,
                        rejectPairs=cop.rejectPairs,
                        alphaAdjusted=cop.alphaAdjusted, alpha=alpha,
                        n=n, p=p, nvarmiss=q, variableNames=variable_names,
                        missingVariables=missing_variables,
                        missingVariableNames=names_missing,
                        fullyObservedVariables=full_variables,
                        missingIndicator=indicators, nSaved=cop.nSaved,
                        pluginMarginal=cop.pluginMarginal,
                        interpretation=cop.interpretation,
                        class_name="mdMAARtest", **{"class": "mdMAARtest"})
        if savesamples:
            result.samples = cop.samples
        return result
    if method == "dtmm":
        if not np.isscalar(maxiter) or not np.isfinite(maxiter) or int(maxiter) != maxiter or maxiter < 1:
            raise ValueError("maxiter must be a positive integer")
        maxiter = integer(maxiter, "maxiter")
        tol = float(tol)
        if not np.isfinite(tol) or tol <= 0:
            raise ValueError("tol must be finite and positive")
        nimputations = integer(nimputations, "nimputations", minimum=2)
        completed, imputation_info = _prepare_imputations(
            data, imputed, nimputations, maxiter, tol, random_state
        )
        dtmm = _dtmm_test(completed, indicators, missing_variables,
                          full_variables, alpha, ridge, maxiter, tol)
        interpretation = (
            "The direct mechanism test rejects at least one MAAR restriction."
            if dtmm.reject else
            "The direct mechanism test does not reject the tested MAAR restrictions."
        )
        result = Result(method=method, reject=dtmm.reject,
                        whichReject=dtmm.whichReject, pvalue=dtmm.pvalue,
                        stat=dtmm.stat, df1=dtmm.df1, df2=dtmm.df2,
                        relativeIncrease=dtmm.relativeIncrease, dL=dtmm.dL,
                        deviance=dtmm.deviance,
                        alphaAdjusted=dtmm.alphaAdjusted, alpha=alpha,
                        n=n, p=p, nvarmiss=q, variableNames=variable_names,
                        missingVariables=missing_variables,
                        missingVariableNames=names_missing,
                        fullyObservedVariables=full_variables,
                        missingIndicator=indicators,
                        imputationInfo=imputation_info,
                        imputations=completed, interpretation=interpretation,
                        class_name="mdMAARtest", **{"class": "mdMAARtest"})
        return result

    pvalues = np.ones((q, q))
    statistics = np.full((q, q), np.nan)
    df1 = np.zeros((q, q), dtype=int)
    df2 = np.zeros((q, q), dtype=int)
    fully_observed = data[:, full_variables]
    for response_index, response_column in enumerate(missing_variables):
        response_all = data[:, response_column]
        observed = np.isfinite(response_all)
        response = response_all[observed]
        covariates = fully_observed[observed]
        base = np.column_stack((np.ones(response.size), covariates))
        for indicator_index in range(q):
            if indicator_index == response_index:
                continue
            indicator = indicators[observed, indicator_index]
            full = np.column_stack((base, indicator, covariates * indicator[:, None]))
            rank_base = int(np.linalg.matrix_rank(base))
            rank_full = int(np.linalg.matrix_rank(full))
            numerator_df = rank_full - rank_base
            residual_df = response.size - rank_full
            df1[indicator_index, response_index] = numerator_df
            df2[indicator_index, response_index] = residual_df
            if numerator_df <= 0 or residual_df <= 0:
                continue
            beta_base = _stable_lstsq(base, response, ridge)
            beta_full = _stable_lstsq(full, response, ridge)
            residual_base = response - base @ beta_base
            residual_full = response - full @ beta_full
            sse_base = float(residual_base @ residual_base)
            sse_full = float(residual_full @ residual_full)
            denominator = sse_full / residual_df
            if denominator <= 0:
                statistic, pvalue = np.inf, 0.0
            else:
                statistic = max(sse_base - sse_full, 0.0) / numerator_df / denominator
                pvalue = float(f_distribution.sf(statistic, numerator_df, residual_df))
            statistics[indicator_index, response_index] = statistic
            pvalues[indicator_index, response_index] = pvalue

    number_tests = max(q * (q - 1), 1)
    alpha_adjusted = alpha / number_tests
    reject_pairs = pvalues < alpha_adjusted
    np.fill_diagonal(reject_pairs, False)
    which_reject = reject_pairs.any(axis=1)
    reject = bool(which_reject.any())
    interpretation = (
        "The conditional-mean diagnostic rejects at least one MAAR restriction."
        if reject else
        "The conditional-mean diagnostic does not reject the tested MAAR restrictions."
    )
    result = Result(method=method, reject=reject, whichReject=which_reject,
                  pvalue=pvalues, stat=statistics, df1=df1, df2=df2,
                  rejectPairs=reject_pairs, alpha=alpha,
                  alphaAdjusted=alpha_adjusted, n=n, p=p, nvarmiss=q,
                  variableNames=variable_names,
                  missingVariables=missing_variables,
                  missingVariableNames=names_missing,
                  fullyObservedVariables=full_variables,
                  missingIndicator=indicators,
                  interpretation=interpretation, class_name="mdMAARtest",
                  **{"class": "mdMAARtest"})
    return result


def _stable_lstsq(design, response, ridge):
    """Use least squares, adding ridge stabilization only when needed."""
    if np.linalg.matrix_rank(design) == design.shape[1]:
        singular = np.linalg.svd(design, compute_uv=False)
        if singular[-1] > 1e-12 * singular[0]:
            return np.linalg.lstsq(design, response, rcond=None)[0]
    scale = max(1.0, float(np.trace(design.T @ design)) / design.shape[1])
    penalty = max(ridge, np.finfo(float).eps * scale)
    return np.linalg.solve(design.T @ design + penalty * scale * np.eye(design.shape[1]),
                           design.T @ response)


def _copula_test(data, missing_variables, full_variables, alpha, ridge,
                 niter, burn, thin, pluginthreshold, save_samples,
                 random_state):
    """Sample a Gaussian copula and test outcome-indicator correlations."""
    n, _ = data.shape
    q = len(missing_variables)
    rng = (random_state if isinstance(random_state, np.random.Generator)
           else np.random.default_rng(random_state))
    incomplete = data[:, missing_variables]
    indicators = np.isnan(incomplete).astype(float)
    observed_full = data[:, full_variables]
    raw = np.column_stack((incomplete, indicators, observed_full))
    d = raw.shape[1]
    latent = np.empty((n, d), dtype=float)
    plugin = np.zeros(d, dtype=bool)
    observed_rows = []
    level_codes = []

    for j in range(d):
        observed = np.isfinite(raw[:, j])
        values = raw[observed, j]
        levels, codes = np.unique(values, return_inverse=True)
        if levels.size < 2:
            raise ValueError(f"Copula variable {j} is constant")
        plugin[j] = levels.size > pluginthreshold
        rows = np.flatnonzero(observed)
        observed_rows.append(rows)
        level_codes.append(codes)
        if plugin[j]:
            ranks = rankdata(values, method="max")
            latent[rows, j] = ndtri(np.clip(ranks / (len(values) + 1),
                                             1e-10, 1 - 1e-10))
        else:
            # Initialize each ordered level inside its empirical normal-score interval.
            for level in range(levels.size):
                member = rows[codes == level]
                lower_p = np.sum(codes < level) / (len(values) + 1)
                upper_p = (np.sum(codes <= level) + 1) / (len(values) + 1)
                lo = ndtri(max(lower_p, 1e-10))
                hi = ndtri(min(upper_p, 1 - 1e-10))
                latent[member, j] = rng.uniform(lo, hi, size=len(member))
        latent[~observed, j] = rng.standard_normal(np.sum(~observed))

    covariance = np.cov(latent, rowvar=False, bias=True)
    covariance = _stabilize_spd(covariance, ridge)
    saved_count = (niter - burn) // thin
    draws = np.empty((saved_count, q, q), dtype=float)
    saved_index = 0

    for iteration in range(1, niter + 1):
        for j in rng.permutation(d):
            other = np.arange(d) != j
            block = covariance[np.ix_(other, other)]
            cross = covariance[j, other]
            regression = np.linalg.solve(block, cross)
            mean = latent[:, other] @ regression
            variance = covariance[j, j] - cross @ regression
            sd = np.sqrt(max(float(variance), np.finfo(float).eps))
            rows_observed = observed_rows[j]
            if plugin[j]:
                latent[:, j] = mean + sd * rng.standard_normal(n)
                if len(rows_observed):
                    latent[rows_observed, j] = ndtri(np.clip(
                        rankdata(raw[rows_observed, j], method="max") /
                        (len(rows_observed) + 1), 1e-10, 1 - 1e-10))
                continue

            codes = level_codes[j]
            values_count = len(codes)
            for level in range(int(codes.max()) + 1):
                rows = rows_observed[codes == level]
                lower = (np.max(latent[rows_observed[codes < level], j])
                         if np.any(codes < level) else -np.inf)
                upper = (np.min(latent[rows_observed[codes > level], j])
                         if np.any(codes > level) else np.inf)
                a = (lower - mean[rows]) / sd
                b = (upper - mean[rows]) / sd
                latent[rows, j] = truncnorm.rvs(a, b, loc=mean[rows], scale=sd,
                                                random_state=rng)
            missing_rows = np.flatnonzero(~np.isfinite(raw[:, j]))
            if missing_rows.size:
                latent[missing_rows, j] = (mean[missing_rows] +
                                            sd * rng.standard_normal(missing_rows.size))

        # Conjugate inverse-Wishart update using a Bartlett Wishart draw.
        degrees = d + 2 + n
        psi = (d + 2) * np.eye(d) + latent.T @ latent
        wishart_scale = _stable_inverse(psi, ridge)
        precision_draw = _wishart(wishart_scale, degrees, rng, ridge)
        covariance = _stable_inverse(precision_draw, ridge)

        if iteration > burn and (iteration - burn) % thin == 0:
            sd = np.sqrt(np.maximum(np.diag(covariance), np.finfo(float).eps))
            correlation = covariance / np.outer(sd, sd)
            first = 2 * q
            if len(full_variables):
                c11 = correlation[:first, :first]
                c12 = correlation[:first, first:]
                c22 = correlation[first:, first:]
                conditional = c11 - c12 @ np.linalg.solve(c22, c12.T)
            else:
                conditional = correlation[:first, :first]
            draws[saved_index] = conditional[q:2*q, :q]
            saved_index += 1

    if saved_index != saved_count:
        draws = draws[:saved_index]
    if saved_index == 0:
        raise ValueError("MCMC settings retained no posterior draws")
    tests = max(q * (q - 1), 1)
    alpha_adjusted = alpha / tests
    ci = np.quantile(draws, [alpha_adjusted / 2, .5,
                             1 - alpha_adjusted / 2], axis=0)
    posterior_mean = draws.mean(axis=0)
    posterior_median = ci[1]
    pvalue = 2 * np.minimum(np.mean(draws <= 0, axis=0),
                             np.mean(draws >= 0, axis=0))
    pvalue = np.clip(pvalue, 0, 1)
    reject_pairs = (ci[0] > 0) | (ci[2] < 0)
    if q > 1:
        np.fill_diagonal(reject_pairs, False)
        np.fill_diagonal(pvalue, 1.0)
    which_reject = reject_pairs.any(axis=1)
    reject = bool(which_reject.any())
    interpretation = (
        "The Gaussian-copula diagnostic finds posterior evidence against at least one MAAR restriction."
        if reject else
        "The Gaussian-copula diagnostic finds no posterior evidence against the tested MAAR restrictions."
    )
    return Result(reject=reject, whichReject=which_reject, pvalue=pvalue,
                  stat=posterior_median, CI=ci,
                  posteriorMean=posterior_mean,
                  posteriorMedian=posterior_median,
                  rejectPairs=reject_pairs, alphaAdjusted=alpha_adjusted,
                  nSaved=saved_index, pluginMarginal=plugin,
                  samples=draws if save_samples else None,
                  interpretation=interpretation)


def _stabilize_spd(matrix, ridge):
    matrix = (np.asarray(matrix, dtype=float) +
              np.asarray(matrix, dtype=float).T) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    scale = max(1.0, float(np.trace(np.abs(matrix))) / matrix.shape[0])
    floor = max(float(ridge) * scale, np.finfo(float).eps * scale)
    if eigenvalues[0] < floor:
        matrix = (eigenvectors * np.maximum(eigenvalues, floor)) @ eigenvectors.T
    return (matrix + matrix.T) / 2


def _stable_inverse(matrix, ridge):
    stable = _stabilize_spd(matrix, ridge)
    return np.linalg.solve(stable, np.eye(stable.shape[0]))


def _wishart(scale, degrees, rng, ridge):
    """Draw a Wishart variate via Bartlett decomposition."""
    scale = _stabilize_spd(scale, ridge)
    d = scale.shape[0]
    factor = np.linalg.cholesky(scale)
    bartlett = np.tril(rng.standard_normal((d, d)), -1)
    bartlett[np.diag_indices(d)] = np.sqrt(rng.chisquare(
        degrees - np.arange(d)))
    sample = factor @ bartlett @ bartlett.T @ factor.T
    return _stabilize_spd(sample, ridge)


def _prepare_imputations(data, imputed, nimputations, maxiter, tol, random_state):
    """Validate completed matrices or create stochastic EM imputations."""
    n, p = data.shape
    observed = ~np.isnan(data)
    if imputed is None:
        estimate = mdEM(data, maxiter=maxiter, tol=tol)
        rng = (random_state if isinstance(random_state, np.random.Generator)
               else np.random.default_rng(random_state))
        completed = [mdImputeStochastic(data, estimate.loc, estimate.cov,
                                        random_state=rng)
                     for _ in range(nimputations)]
        info = Result(source="mdEM/mdImputeStochastic",
                      nimputations=nimputations, loc=estimate.loc,
                      cov=estimate.cov, em_iterations=estimate.iter)
        return completed, info

    if isinstance(imputed, (list, tuple)):
        completed = [np.asarray(item, dtype=float) for item in imputed]
    else:
        values = np.asarray(imputed, dtype=float)
        if values.ndim == 2:
            completed = [values]
        elif values.ndim == 3 and values.shape[:2] == (n, p):
            completed = [values[:, :, k] for k in range(values.shape[2])]
        elif values.ndim == 3 and values.shape[1:] == (n, p):
            completed = [values[k] for k in range(values.shape[0])]
        else:
            raise ValueError("imputed must be a completed n-by-p matrix, list, or 3-D array")
    if len(completed) < 2:
        raise ValueError("At least two completed data sets are required for method='dtmm'")
    for index, sample in enumerate(completed):
        if sample.shape != (n, p) or not np.isfinite(sample).all():
            raise ValueError(f"Imputation {index} must be a finite n-by-p matrix")
        scale = max(1.0, float(np.max(np.abs(data[observed]))))
        if np.any(np.abs(sample[observed] - data[observed]) > 100*np.finfo(float).eps*scale):
            warnings.warn(f"Imputation {index} changes observed data values", RuntimeWarning)
    info = Result(source="user supplied", nimputations=len(completed),
                  loc=None, cov=None)
    return completed, info


def _dtmm_test(imputations, indicators, missing_variables, full_variables,
               alpha, ridge, maxiter, tol):
    """Pool nested logistic likelihood-ratio tests across imputations."""
    m_count = len(imputations)
    q = len(missing_variables)
    n = imputations[0].shape[0]
    small_design = np.column_stack((np.ones(n), imputations[0][:, full_variables]))
    pvalues = np.full(q, np.nan)
    statistics = np.full(q, np.nan)
    relative_increase = np.full(q, np.nan)
    d_l = np.full(q, np.nan)
    df1 = np.full(q, q, dtype=int)
    df2 = np.full(q, np.nan)
    deviance = []
    for k in range(q):
        response = indicators[:, k]
        small_fit = _logistic_fit(small_design, response, maxiter, tol, ridge)
        full_designs = [np.column_stack((small_design, sample[:, missing_variables]))
                        for sample in imputations]
        full_fits = [_logistic_fit(design, response, maxiter, tol, ridge)
                     for design in full_designs]
        pooled_beta = np.mean([fit.beta for fit in full_fits], axis=0)
        dev_full_mle = np.array([fit.deviance for fit in full_fits])
        dev_full_pooled = np.array([_logistic_deviance(design, response, pooled_beta)
                                    for design in full_designs])
        dev_small = small_fit.deviance
        dev_l[k] = max(float(dev_small - dev_full_pooled.mean()), 0.0)
        r_l = ((m_count + 1) / (q * (m_count - 1))) * float(
            np.mean(dev_full_pooled - dev_full_mle))
        r_l = max(r_l, 0.0)
        relative_increase[k] = r_l
        statistic = dev_l[k] / (q * (1.0 + r_l))
        statistics[k] = statistic
        v = q * (m_count - 1)
        if r_l <= np.sqrt(np.finfo(float).eps):
            denominator_df = np.inf
            pvalue = float(chi2.sf(q * statistic, q))
        else:
            if v > 4:
                denominator_df = 4 + (v - 4) * (1 + (1 - 2/v) / r_l)**2
            else:
                denominator_df = v * (1 + 1/q) * (1 + 1/r_l)**2 / 2
            pvalue = float(f_distribution.sf(statistic, q, denominator_df))
        df2[k] = denominator_df
        pvalues[k] = pvalue
        deviance.append(Result(fullMLE=dev_full_mle,
                               smallMLE=float(dev_small),
                               fullPooled=dev_full_pooled,
                               smallPooled=float(dev_small)))
    alpha_adjusted = alpha / q
    which_reject = pvalues < alpha_adjusted
    return Result(pvalue=pvalues, stat=statistics, df1=df1, df2=df2,
                  relativeIncrease=relative_increase, dL=d_l,
                  deviance=deviance, alphaAdjusted=alpha_adjusted,
                  whichReject=which_reject, reject=bool(which_reject.any()))


def _logistic_fit(design, response, maxiter, tol, ridge):
    """Fit a logistic regression by safeguarded Newton/IRLS iterations."""
    beta = np.zeros(design.shape[1])
    loglik = _logistic_loglik(design, response, beta)
    converged = False
    for iteration in range(1, maxiter + 1):
        mean = expit(design @ beta)
        weights = np.maximum(mean * (1.0 - mean), 1e-10)
        gradient = design.T @ (response - mean)
        information = design.T @ (weights[:, None] * design)
        scale = max(1.0, float(np.trace(information)) / max(design.shape[1], 1))
        if np.linalg.cond(information) > 1e12:
            penalty = max(ridge, np.finfo(float).eps * scale)
            information = information + penalty * scale * np.eye(design.shape[1])
        try:
            step = np.linalg.solve(information, gradient)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Logistic information matrix is singular") from exc
        factor = 1.0
        beta_new = beta + step
        likelihood_new = _logistic_loglik(design, response, beta_new)
        while likelihood_new < loglik and factor > 2**-20:
            factor *= 0.5
            beta_new = beta + factor * step
            likelihood_new = _logistic_loglik(design, response, beta_new)
        if np.max(np.abs(beta_new - beta)) <= tol * (1 + np.max(np.abs(beta))):
            beta, loglik, converged = beta_new, likelihood_new, True
            break
        beta, loglik = beta_new, likelihood_new
    if not converged:
        warnings.warn("A logistic fit did not converge within maxiter", RuntimeWarning)
    return Result(beta=beta, loglik=float(loglik), deviance=float(-2*loglik),
                  iterations=iteration, converged=converged)


def _logistic_loglik(design, response, beta):
    eta = design @ beta
    return float(np.sum(response * -np.logaddexp(0.0, -eta)
                        + (1-response) * -np.logaddexp(0.0, eta)))


def _logistic_deviance(design, response, beta):
    return -2 * _logistic_loglik(design, response, beta)
