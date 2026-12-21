"""Hawkins and Anderson-Darling diagnostics for missing completely at random."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import betainc
from scipy.stats import chi2

from ._common import Result, integer
from .mdEM import mdEM
from .mdImputeStochastic import mdImputeStochastic


def _pattern_groups(mask):
    groups = {}
    for index, row in enumerate(mask):
        groups.setdefault(tuple(row.tolist()), []).append(index)
    patterns = np.asarray(list(groups), dtype=bool)
    indices = np.empty(len(mask), dtype=int)
    counts = np.empty(len(groups), dtype=int)
    for group, rows in enumerate(groups.values()):
        indices[rows] = group
        counts[group] = len(rows)
    return patterns, indices, counts


def _stabilize_spd(matrix, ridge):
    matrix = (matrix + matrix.T) / 2
    scale = max(1.0, float(np.trace(np.abs(matrix))) / len(matrix))
    if ridge:
        matrix = matrix + ridge * scale * np.eye(len(matrix))
    values, vectors = np.linalg.eigh(matrix)
    floor = max(ridge * scale, np.finfo(float).eps * scale)
    return (vectors * np.maximum(values, floor)) @ vectors.T


def _hawkins(data, pattern_index, ridge):
    n, p = data.shape
    groups = np.unique(pattern_index)
    g = len(groups)
    centered = []
    sizes = np.empty(g, dtype=int)
    pooled = np.zeros((p, p), dtype=float)
    for r, group in enumerate(groups):
        sample = data[pattern_index == group]
        sizes[r] = len(sample)
        sample_centered = sample - sample.mean(axis=0)
        centered.append(sample_centered)
        pooled += sample_centered.T @ sample_centered
    covariance = _stabilize_spd(pooled / (n - g), ridge)
    inverse = np.linalg.solve(covariance, np.eye(p))
    df2 = n - g - p
    transformed, uniforms = [], []
    for sample, nr in zip(centered, sizes):
        mahalanobis = np.einsum("ij,jk,ik->i", sample, inverse, sample)
        h = nr * mahalanobis
        denominator = p * ((nr - 1) * (n - g) - h)
        if np.any(denominator <= 0):
            raise ValueError("Hawkins transformation has a nonpositive denominator; check pattern sizes and covariance")
        fstat = df2 * h / denominator
        z = df2 / (df2 + p * fstat)
        uniforms.append(betainc(df2 / 2, p / 2, z))
        transformed.append(fstat)
    return Result(Fij=transformed, A=uniforms, groupSizes=sizes, pooledCov=covariance)


def _shifted_legendre(values, order=4):
    values = np.asarray(values, dtype=float)
    z = 2 * values - 1
    output = np.empty(z.shape + (order,), dtype=float)
    previous = np.ones_like(z)
    current = z.copy()
    output[..., 0] = np.sqrt(3) * current
    for degree in range(2, order + 1):
        following = ((2 * degree - 1) * z * current - (degree - 1) * previous) / degree
        output[..., degree - 1] = np.sqrt(2 * degree + 1) * following
        previous, current = current, following
    return output


def _neyman_pvalue(values, nsimul, usechisq, rng):
    values = np.asarray(values, dtype=float).reshape(-1)
    n = len(values)
    statistic = float(np.sum(_shifted_legendre(values).sum(axis=0) ** 2) / n)
    if n >= usechisq:
        return statistic, float(chi2.sf(statistic, 4))
    simulated = rng.random((nsimul, n))
    statistics = np.sum(_shifted_legendre(simulated).sum(axis=1) ** 2, axis=1) / n
    return statistic, float(np.mean(statistics > statistic))


def _anderson_darling(samples):
    group_sizes = np.asarray([len(group) for group in samples], dtype=int)
    k = len(samples)
    pooled = np.concatenate(samples)
    n = len(pooled)
    group_values = [np.asarray(group, dtype=float).copy() for group in samples]
    maximum = max(float(np.max(group)) for group in group_values)
    for r, group in enumerate(group_values):
        matches = np.flatnonzero(group == maximum)
        if matches.size:
            group_values[r] = np.delete(group, matches[-1])
            break
    ordered = np.sort(np.concatenate(group_values))
    distinct, multiplicities = np.unique(ordered, return_counts=True)
    pooled_counts = np.cumsum(multiplicities)
    valid = pooled_counts < n
    distinct = distinct[valid]
    multiplicities = multiplicities[valid]
    pooled_counts = pooled_counts[valid]
    raw = np.zeros(k, dtype=float)
    for r, group in enumerate(group_values):
        group_counts = np.searchsorted(np.sort(group), distinct, side="right")
        denominator = pooled_counts * (n - pooled_counts)
        numerator = (n * group_counts - group_sizes[r] * pooled_counts) ** 2
        raw[r] = np.sum(multiplicities * numerator / denominator) / group_sizes[r]
    statistic = float(raw.sum() / n)
    contributions = raw / n

    harmonic_numbers = np.cumsum(1.0 / np.arange(1, n, dtype=float))
    H = float(harmonic_numbers[-1])
    indices = np.arange(1, n - 1)
    G = float(np.sum((H - harmonic_numbers[indices - 1]) / (n - indices)))
    inverse_size_sum = float(np.sum(1 / group_sizes))
    a = (4 * G - 6) * (k - 1) + (10 - 6 * G) * inverse_size_sum
    b = ((2 * G - 4) * k**2 + 8 * H * k + (2 * G - 14 * H - 4) * inverse_size_sum
         - 8 * H + 4 * G - 6)
    c = ((6 * H + 2 * G - 2) * k**2 + (4 * H - 4 * G + 6) * k
         + (2 * H - 6) * inverse_size_sum + 4 * H)
    d = (2 * H + 6) * k**2 - 4 * H * k
    variance = max(float((a * n**3 + b * n**2 + c * n + d)
                         / ((n - 1) * (n - 2) * (n - 3))), 0.0)
    standardized = (np.sign(statistic - (k - 1)) * np.inf if variance == 0 else
                    (statistic - (k - 1)) / np.sqrt(variance))
    b0 = np.array([.675, 1.281, 1.645, 1.960, 2.326])
    b1 = np.array([-.245, .250, .678, 1.149, 1.822])
    b2 = np.array([-.105, -.305, -.362, -.391, -.396])
    logits = np.array([1.09861228866811, 2.19722457733622, 2.94443897916644,
                       3.66356164612965, 4.59511985013459])
    quantiles = b0 + b1 / np.sqrt(k - 1) + b2 / (k - 1)
    selected = slice(1, 5) if standardized <= quantiles[2] else slice(0, 4)
    logit = float(CubicSpline(quantiles[selected], logits[selected], extrapolate=True)(standardized))
    pvalue = float(1 / (1 + np.exp(np.clip(logit, -700, 700))))
    return Result(PValue=pvalue, Statistic=statistic,
                  GroupContributions=contributions, Standardized=float(standardized),
                  Variance=variance)


def _normalize_imputations(imputed, data):
    n, p = data.shape
    if isinstance(imputed, (list, tuple)):
        values = [np.asarray(value, dtype=float) for value in imputed]
    else:
        array = np.asarray(imputed, dtype=float)
        if array.ndim == 2:
            values = [array]
        elif array.ndim == 3:
            values = [array[:, :, j] for j in range(array.shape[2])]
        else:
            raise ValueError("imputed must be an (n,p) matrix, (n,p,M) array, or a sequence of matrices")
    if not values:
        raise ValueError("at least one completed data set is required")
    observed = ~np.isnan(data)
    for value in values:
        if value.shape != (n, p) or np.isnan(value).any() or not np.isfinite(value).all():
            raise ValueError("each imputed data set must be finite, complete, and match the shape of Y")
        if not np.allclose(value[observed], data[observed], rtol=1e-10, atol=1e-12):
            raise ValueError("imputed data sets must preserve observed entries")
    return values


def mdJJtest(Y, *, imputed=None, nimputations=5, minn=6, method="auto",
             nsimul=10000, usechisq=30, alpha=0.05, maxiter=200,
             tol=1e-7, ridge=1e-10, random_state=None):
    """Test missingness patterns using Hawkins and k-sample rank diagnostics.

    Completed data sets are generated from a joint-normal EM fit when they
    are not supplied. Hawkins' test checks pattern-specific distance
    probabilities for uniformity; the Anderson-Darling branch compares
    those probabilities across patterns. No plots or console output are
    produced.

    Parameters follow the corresponding FSDA function; ``imputed`` accepts
    a completed matrix, an ``(n,p,M)`` array, or a sequence of completed
    matrices. ``random_state`` controls stochastic imputations and small-
    sample Neyman calibration.
    """
    data = np.asarray(Y, dtype=float)
    if data.ndim != 2 or data.shape[0] < 4 or data.shape[1] < 2 or np.isinf(data).any():
        raise ValueError("Y must be a numeric matrix with at least four rows and two columns; NaN denotes missingness")
    if np.any(np.all(np.isnan(data), axis=0)):
        raise ValueError("every variable must contain at least one observed value")
    for j in range(data.shape[1]):
        observed = data[~np.isnan(data[:, j]), j]
        if np.ptp(observed) == 0:
            raise ValueError("constant variables are not supported")
    method = str(method).lower()
    if method not in {"auto", "hawkins", "nonparametric"}:
        raise ValueError("method must be 'auto', 'hawkins', or 'nonparametric'")
    nimputations = integer(nimputations, "nimputations")
    minn = integer(minn, "minn", 2)
    nsimul = integer(nsimul, "nsimul", 100)
    usechisq = integer(usechisq, "usechisq", 2)
    maxiter = integer(maxiter, "maxiter")
    alpha, tol, ridge = float(alpha), float(tol), float(ridge)
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    if not np.isfinite(tol) or tol <= 0 or not np.isfinite(ridge) or ridge < 0:
        raise ValueError("tol must be positive and ridge nonnegative")

    n, p = data.shape
    patterns_original, index_original, counts_original = _pattern_groups(np.isnan(data))
    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    loc = cov = None
    if imputed is None:
        em = mdEM(data, maxiter=maxiter, tol=tol)
        loc, cov = em.loc, em.cov
        completed = [mdImputeStochastic(data, loc, cov, random_state=rng)
                     for _ in range(nimputations)]
    else:
        completed = _normalize_imputations(imputed, data)

    remove_pattern = counts_original < minn
    removed_rows = remove_pattern[index_original]
    if np.all(removed_rows):
        raise ValueError("all rows belong to missingness patterns smaller than minn")
    used = data[~removed_rows]
    completed = [value[~removed_rows] for value in completed]
    patterns, indices, counts = _pattern_groups(np.isnan(used))
    g = len(counts)
    n_used = len(used)
    if g < 2 or np.any(counts < 2):
        raise ValueError("at least two retained patterns with two or more rows are required")
    if n_used - g - p <= 0:
        raise ValueError("insufficient residual degrees of freedom for Hawkins' transformation")

    details = [_hawkins(value, indices, ridge) for value in completed]
    hawkins_stat = np.array([], dtype=float)
    hawkins_p = np.array([], dtype=float)
    hawkins_df = 2 * g
    if method in {"auto", "hawkins"}:
        hawkins_stat = np.zeros(len(details))
        hawkins_p = np.zeros(len(details))
        for m, detail in enumerate(details):
            pattern_p = []
            pattern_stat = []
            for uniforms in detail.A:
                stat, pv = _neyman_pvalue(uniforms, nsimul, usechisq, rng)
                pattern_stat.append(stat)
                pattern_p.append(max(pv, 1 / nsimul) if pv == 0 else pv)
            detail.NeymanStat = np.asarray(pattern_stat)
            detail.NeymanP = np.asarray(pattern_p)
            detail.HawkinsContributions = -2 * np.log(detail.NeymanP)
            hawkins_stat[m] = detail.HawkinsContributions.sum()
            hawkins_p[m] = chi2.sf(hawkins_stat[m], hawkins_df)

    run_ad = method == "nonparametric" or (method == "auto" and np.any(hawkins_p < alpha))
    ad_stat = np.array([], dtype=float)
    ad_p = np.array([], dtype=float)
    if run_ad:
        outputs = [_anderson_darling(detail.Fij) for detail in details]
        ad_stat = np.asarray([value.Statistic for value in outputs])
        ad_p = np.asarray([value.PValue for value in outputs])
        for detail, output in zip(details, outputs):
            detail.AndersonDarling = output

    use_hawkins = method == "hawkins" or (method == "auto" and not run_ad)
    if use_hawkins:
        statistic, pvalue, df = float(np.median(hawkins_stat)), float(np.median(hawkins_p)), hawkins_df
    else:
        statistic, pvalue, df = float(np.median(ad_stat)), float(np.median(ad_p)), None
    mean_hawkins = (np.mean([detail.HawkinsContributions for detail in details], axis=0)
                    if hawkins_p.size else np.array([], dtype=float))
    mean_ad = (np.mean([detail.AndersonDarling.GroupContributions for detail in details], axis=0)
               if ad_p.size else np.array([], dtype=float))
    if use_hawkins:
        interpretation = ("Hawkins' test is significant; under multivariate normality this is evidence against MCAR."
                          if pvalue < alpha else
                          "Hawkins' test is not significant; there is no evidence against multivariate normality or MCAR.")
    elif method == "nonparametric":
        interpretation = ("The Anderson-Darling rank test is significant and rejects MCAR within the MCAR-versus-MAR framework."
                          if pvalue < alpha else
                          "The Anderson-Darling rank test is not significant; there is no evidence against MCAR.")
    elif pvalue < alpha:
        interpretation = "The Anderson-Darling rank test is significant and provides evidence against MCAR."
    else:
        interpretation = "Hawkins triggered the rank diagnostic, but its median Anderson-Darling p-value is not significant."

    return Result(
        stat=statistic, pvalue=pvalue, df=df, method=method, alpha=alpha,
        minn=minn, nsimul=nsimul, usechisq=usechisq,
        nimputations=len(completed), n=n, nused=n_used, p=p,
        patterns=patterns, patternCounts=counts, npatterns=g,
        idxPatterns=indices, removedRows=removed_rows,
        removedPatterns=patterns_original[remove_pattern],
        hawkinsStat=hawkins_stat, hawkinsDF=hawkins_df,
        hawkinsP=hawkins_p, ADstat=ad_stat, ADpvalue=ad_p,
        loc=loc, cov=cov, details=details,
        meanHawkinsContribution=mean_hawkins,
        meanADContribution=mean_ad,
        interpretation=interpretation,
    )
