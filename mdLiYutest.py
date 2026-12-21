"""Bootstrap energy-distance test of missing completely at random."""
from collections import OrderedDict

import numpy as np
from scipy.spatial.distance import cdist, pdist

from ._common import Result, integer


def _li_yu_statistic(groups, patterns, counts):
    """Return the Li-Yu statistic and its between/within components."""
    n = int(np.sum(counts))
    s = len(groups)
    within_parts = np.zeros(s, dtype=float)
    for i, (group, observed, ni) in enumerate(zip(groups, patterns, counts)):
        if np.any(observed) and ni > 1:
            within_parts[i] = float(np.sum(pdist(group[:, observed])) / ni)
    within = float(within_parts.sum())

    between = 0.0
    comparable = 0
    for i in range(s - 1):
        for j in range(i + 1, s):
            common = patterns[i] & patterns[j]
            if not np.any(common):
                continue
            left = groups[i][:, common]
            right = groups[j][:, common]
            cross = float(cdist(left, right).mean())
            left_mean = float(pdist(left).sum() * 2 / (len(left) ** 2)) if len(left) > 1 else 0.0
            right_mean = float(pdist(right).sum() * 2 / (len(right) ** 2)) if len(right) > 1 else 0.0
            distance = 2 * cross - left_mean - right_mean
            scale = max(1.0, abs(2 * cross), abs(left_mean), abs(right_mean))
            if distance < 0 and abs(distance) <= 100 * np.finfo(float).eps * scale:
                distance = 0.0
            between += counts[i] * counts[j] / (2 * n) * distance
            comparable += 1

    if comparable == 0 or n <= s:
        return np.nan, between, within, within_parts
    if within <= 0:
        return (np.inf if between > 0 else np.nan), between, within, within_parts
    statistic = (between / (s - 1)) / (within / (n - s))
    return float(statistic), float(between), within, within_parts


def mdLiYutest(Y, *, alpha=0.05, nboot=500, standardize=False,
               random_state=None):
    """Test MCAR using pairwise energy distances and a complete-case bootstrap.

    Missingness patterns retain their observed frequencies in every bootstrap
    replicate. The returned result is numerical and contains no plots or console
    output.

    Parameters
    ----------
    Y : array_like, shape (n, p)
        Numeric data matrix. Use NaN for missing entries.
    alpha : float, default=0.05
        Upper-tail bootstrap significance level in (0, 1).
    nboot : int, default=500
        Number of bootstrap replications.
    standardize : bool, default=False
        If true, center and scale columns using the complete-case median and
        normalized median absolute deviation.
    random_state : int or numpy.random.Generator, optional
        Random source for reproducible bootstrap samples.

    Returns
    -------
    Result
        Statistic, empirical p-value, critical value, pattern summaries,
        bootstrap statistics, and the interpretation of the test decision.
    """
    data = np.asarray(Y, dtype=float)
    if (data.ndim != 2 or not data.shape[0] or not data.shape[1]
            or np.isinf(data).any()):
        raise ValueError("Y must be a nonempty matrix with NaNs for missing values and no infinities")
    alpha = float(alpha)
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    nboot = integer(nboot, "nboot")
    if not isinstance(standardize, (bool, np.bool_)):
        raise ValueError("standardize must be boolean")

    n, p = data.shape
    pattern_rows = OrderedDict()
    observed_mask = ~np.isnan(data)
    for row, mask in enumerate(observed_mask):
        pattern_rows.setdefault(tuple(mask.tolist()), []).append(row)
    pattern_items = list(pattern_rows.items())
    complete_index = next((i for i, (pat, _) in enumerate(pattern_items)
                           if all(pat)), None)
    if complete_index is None:
        raise ValueError("at least one complete case is required")
    pattern_items.insert(0, pattern_items.pop(complete_index))
    patterns = np.asarray([pat for pat, _ in pattern_items], dtype=bool)
    counts = np.asarray([len(rows) for _, rows in pattern_items], dtype=int)
    s = len(counts)
    if s < 2:
        raise ValueError("at least two distinct missingness patterns are required")
    if n <= s:
        raise ValueError("the statistic is undefined when n is not greater than the number of patterns")

    complete = data[np.asarray(pattern_items[0][1]), :].copy()
    if standardize:
        center = np.median(complete, axis=0)
        scale = 1.482602218505602 * np.median(np.abs(complete - center), axis=0)
        if np.any(~np.isfinite(scale) | (scale <= 0)):
            raise ValueError("complete-case normalized MAD must be positive for every variable")
        data = (data - center) / scale
    else:
        center = scale = None

    groups = [data[np.asarray(rows), :] for _, rows in pattern_items]
    complete = groups[0]
    statistic, between, within, within_parts = _li_yu_statistic(groups, patterns, counts)
    if not np.isfinite(statistic):
        raise ValueError("the Li-Yu statistic is undefined; check dispersion and comparable patterns")

    rng = (random_state if isinstance(random_state, np.random.Generator)
           else np.random.default_rng(random_state))
    n_complete = len(complete)
    bootstrap = np.empty(nboot, dtype=float)
    for b in range(nboot):
        sampled = complete[rng.integers(n_complete, size=n)]
        sampled_groups = []
        start = 0
        for pattern, count in zip(patterns, counts):
            group = sampled[start:start + count].copy()
            group[:, ~pattern] = np.nan
            sampled_groups.append(group)
            start += count
        bootstrap[b] = _li_yu_statistic(sampled_groups, patterns, counts)[0]
    if np.any(~np.isfinite(bootstrap)):
        raise ValueError("a bootstrap statistic is undefined; complete cases may have insufficient variability")

    critical = float(np.sort(bootstrap)[max(0, min(nboot - 1, int(np.ceil((1-alpha)*nboot)) - 1))])
    pvalue = float(np.mean(bootstrap >= statistic))
    reject = bool(statistic > critical)
    pattern_info = Result(
        nPattern=counts.copy(),
        pObserved=patterns.sum(axis=1),
        pMissing=p - patterns.sum(axis=1),
        WContribution=within_parts.copy(),
        rowNames=["".join("1" if v else "0" for v in pattern) for pattern in patterns],
    )
    return Result(
        stat=statistic, pvalue=pvalue, reject=reject, criticalValue=critical,
        alpha=alpha, nboot=nboot, standardize=bool(standardize),
        center=None if center is None else center.copy(),
        scale=None if scale is None else scale.copy(),
        bootstrapStat=bootstrap, B=between, W=within, n=n, p=p,
        npatterns=s, patterns=patterns, patternCounts=counts,
        patternInfo=pattern_info, nComplete=n_complete,
        completeFraction=n_complete/n,
        interpretation=(
            "The test rejects the observed-data homogeneity restrictions implied by MCAR."
            if reject else
            "The test does not reject the observed-data homogeneity restrictions implied by MCAR; this does not prove MCAR."
        ),
    )
