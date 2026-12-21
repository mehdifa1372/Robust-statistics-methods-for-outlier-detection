"""Trimmed clustering for mixtures of linear regression models."""

import numpy as np
from scipy.special import logsumexp

from ._common import Result, integer, least_squares, normal_consistency, subset_indices
from .restreigen import restreigen
from .logmvnpdfFS import logmvnpdfFS


def _design(X, intercept):
    return np.column_stack((np.ones(X.shape[0]), X)) if intercept else X.copy()


def _weights_update(design, y, R, common_slope, intercept):
    k, p = R.shape[1], design.shape[1]
    beta = np.empty((p, k))
    if not common_slope:
        for j in range(k):
            beta[:, j] = least_squares(design, y, R[:, j])
        return beta
    offset = int(intercept)
    predictors = design[:, offset:]
    if predictors.shape[1] == 0:
        raise ValueError("commonslope requires at least one explanatory variable")
    if intercept:
        lhs = np.zeros((predictors.shape[1], predictors.shape[1]))
        rhs = np.zeros(predictors.shape[1])
        means_x, means_y = [], []
        for j in range(k):
            mass = R[:, j].sum()
            if mass <= 1e-10:
                raise np.linalg.LinAlgError("Empty cluster")
            mx = R[:, j] @ predictors / mass
            my = float(R[:, j] @ y / mass)
            centered_x = predictors - mx
            centered_y = y - my
            lhs += centered_x.T @ (centered_x * R[:, j, None])
            rhs += centered_x.T @ (R[:, j] * centered_y)
            means_x.append(mx)
            means_y.append(my)
        slopes = np.linalg.solve(lhs, rhs)
        beta[0, :] = np.asarray(means_y) - np.asarray(means_x) @ slopes
        beta[1:, :] = slopes[:, None]
    else:
        shared = least_squares(predictors, y, R.sum(axis=1))
        beta[:] = shared[:, None]
    return beta


def _constrain_variances(variances, sizes, factor):
    floor = max(np.finfo(float).tiny, np.max(variances) * 1e-10)
    return restreigen(np.maximum(variances, floor)[None, :], sizes, factor).reshape(-1)


def _fit_state(y, X, design, beta, variances, proportions, means_x, covs_x,
               h, mixt, equalweights, cwm):
    n, k = len(y), beta.shape[1]
    logjoint = np.empty((n, k))
    for j in range(k):
        residual = y - design @ beta[:, j]
        logjoint[:, j] = (-0.5 * (np.log(2 * np.pi * variances[j]) + residual**2 / variances[j])
                          + np.log(proportions[j]))
        if cwm:
            logjoint[:, j] += logmvnpdfFS(X, means_x[j], covs_x[j])
    mixture_log = logsumexp(logjoint, axis=1)
    labels = np.argmax(logjoint, axis=1)
    contributions = mixture_log if mixt == 2 else np.max(logjoint, axis=1)
    retained = np.argsort(-contributions, kind="stable")[:h]
    post = np.exp(logjoint - mixture_log[:, None])
    R = post if mixt == 2 else np.eye(k)[labels]
    R = R.copy()
    R[np.setdiff1d(np.arange(n), retained)] = 0
    objective = float(contributions[retained].sum())
    return objective, labels, retained, R, post, logjoint, mixture_log


def _fit_start(y, X, design, subsets, h, restr, mixt, equalweights,
               common_slope, cwm, max_iter, tol, rng):
    n, k, q = len(y), len(subsets) // design.shape[1], X.shape[1]
    p = design.shape[1]
    beta = np.column_stack([least_squares(design[group], y[group])
                            for group in subsets.reshape(k, p)])
    variances = np.array([np.mean((y[group] - design[group] @ beta[:, j])**2)
                          for j, group in enumerate(subsets.reshape(k, p))])
    variances = _constrain_variances(variances, np.ones(k), restr[0])
    proportions = np.full(k, 1 / k)
    means_x, covs_x = None, None
    if cwm:
        means_x = np.array([X[group].mean(axis=0) for group in subsets.reshape(k, p)])
        covs_x = np.array([np.cov(X[group], rowvar=False, ddof=1) for group in subsets.reshape(k, p)])
        covs_x = np.asarray(covs_x).reshape(k, q, q)
        global_cov = np.atleast_2d(np.cov(X, rowvar=False))
        ridge = max(float(np.trace(global_cov)) / max(q, 1), 1.0) * 1e-8
        covs_x += ridge * np.eye(q)[None, :, :]
        vals = np.stack([np.linalg.eigvalsh(cov) for cov in covs_x], axis=1)
        vals = restreigen(vals, np.ones(k), restr[1])
        covs_x = np.stack([(vec * vals[:, j]) @ vec.T
                           for j, (_, vec) in enumerate([np.linalg.eigh(c) for c in covs_x])])

    state = _fit_state(y, X, design, beta, variances, proportions,
                       means_x, covs_x, h, mixt, equalweights, cwm)
    history = [state[0]]
    converged = False
    iteration = 0
    for iteration in range(1, max_iter + 1):
        sizes = state[3].sum(axis=0)
        if np.any(sizes <= 1e-10):
            raise np.linalg.LinAlgError("Empty cluster")
        new_beta = _weights_update(design, y, state[3], common_slope,
                                   design.shape[1] == X.shape[1] + 1)
        residuals = np.column_stack([y - design @ new_beta[:, j] for j in range(k)])
        new_variances = np.sum(state[3] * residuals**2, axis=0) / sizes
        new_variances = _constrain_variances(new_variances, sizes, restr[0])
        new_proportions = np.full(k, 1 / k) if equalweights else sizes / sizes.sum()
        new_means_x, new_covs_x = means_x, covs_x
        if cwm:
            new_means_x = state[3].T @ X / sizes[:, None]
            new_covs_x = np.empty((k, q, q))
            for j in range(k):
                diff = X - new_means_x[j]
                new_covs_x[j] = (diff * state[3][:, j, None]).T @ diff / sizes[j]
            global_cov = np.atleast_2d(np.cov(X, rowvar=False))
            ridge = max(float(np.trace(global_cov)) / max(q, 1), 1.0) * 1e-10
            new_covs_x += ridge * np.eye(q)[None, :, :]
            eigens = np.empty((q, k))
            rotations = []
            for j in range(k):
                eigens[:, j], vec = np.linalg.eigh(new_covs_x[j])
                rotations.append(vec)
            eigens = restreigen(np.maximum(eigens, ridge * 1e-4), sizes, restr[1])
            new_covs_x = np.stack([rotations[j] @ np.diag(eigens[:, j]) @ rotations[j].T
                                   for j in range(k)])
        new_state = _fit_state(y, X, design, new_beta, new_variances,
                               new_proportions, new_means_x, new_covs_x,
                               h, mixt, equalweights, cwm)
        if new_state[0] < state[0] - 1e-9 * max(1., abs(state[0])):
            break
        gain = new_state[0] - state[0]
        beta, variances, proportions = new_beta, new_variances, new_proportions
        means_x, covs_x, state = new_means_x, new_covs_x, new_state
        history.append(state[0])
        if gain <= tol * max(1., abs(state[0])):
            converged = True
            break
    return (state[0], beta, variances, proportions, means_x, covs_x,
            state, subsets.copy(), converged, iteration, np.asarray(history))


def tclustreg(y, X, k, restrfact=12, alphaLik=0.0, alphaX=0.0, *,
              intercept=True, mixt=0, equalweights=False, nsamp=100,
              refsteps=10, reftol=1e-7, commonslope=False,
              random_state=None):
    """Fit trimmed clusters of linear regressions to response and predictor data."""
    response = np.asarray(y, dtype=float).reshape(-1)
    predictors = np.asarray(X, dtype=float)
    if predictors.ndim == 1:
        predictors = predictors[:, None]
    if predictors.ndim != 2 or predictors.shape[0] != response.size or predictors.shape[1] == 0:
        raise ValueError("X must be a nonempty matrix with one row per response")
    complete = np.isfinite(response) & np.isfinite(predictors).all(axis=1)
    units = np.flatnonzero(complete)
    response, predictors = response[complete], predictors[complete]
    n, q = predictors.shape
    if n == 0:
        raise ValueError("y and X contain no complete observations")
    k = integer(k, "k")
    if not isinstance(intercept, (bool, np.bool_)) or not isinstance(commonslope, (bool, np.bool_)):
        raise ValueError("intercept and commonslope must be boolean")
    mixt = integer(mixt, "mixt", minimum=0)
    if mixt not in (0, 1, 2):
        raise ValueError("mixt must be 0, 1, or 2")
    if not isinstance(equalweights, (bool, np.bool_)):
        raise ValueError("equalweights must be boolean")
    if mixt > 0:
        equalweights = True
    alphaX = float(alphaX)
    if alphaX not in (0.0, 1.0):
        raise ValueError("This implementation supports alphaX=0 or alphaX=1")
    cwm = alphaX == 1.0
    if np.isscalar(restrfact):
        restriction = np.array([float(restrfact), float(restrfact)])
    else:
        restriction = np.asarray(restrfact, dtype=float).reshape(-1)
        if restriction.size == 1:
            restriction = np.repeat(restriction, 2)
    if restriction.size != 2 or not np.isfinite(restriction).all() or np.any(restriction < 1):
        raise ValueError("restrfact must be a scalar or pair of finite values >= 1")
    alphaLik = float(alphaLik)
    if not np.isfinite(alphaLik) or alphaLik < 0:
        raise ValueError("alphaLik must be nonnegative")
    h = (int(np.floor(n * (1 - alphaLik))) if alphaLik < 1
         else n - integer(alphaLik, "alphaLik", minimum=2))
    design = _design(predictors, intercept)
    r = design.shape[1]
    if h < k * r or h > n:
        raise ValueError("alphaLik leaves too few observations or exceeds the sample size")
    if not np.isfinite(response).all() or np.linalg.matrix_rank(design) < r:
        raise ValueError("The regression design must have full column rank")
    max_iter = integer(refsteps, "refsteps", minimum=0)
    reftol = float(reftol)
    if not np.isfinite(reftol) or reftol <= 0:
        raise ValueError("reftol must be finite and positive")

    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    if np.isscalar(nsamp):
        nsamp = integer(nsamp, "nsamp", minimum=0)
        subset_list = [row for row in subset_indices(n, k * r, nsamp, rng)]
    else:
        subset_matrix = np.asarray(nsamp)
        if subset_matrix.ndim != 2 or subset_matrix.shape[1] != k * r:
            raise ValueError("Explicit nsamp must have k*design_columns zero-based indices per row")
        if not np.issubdtype(subset_matrix.dtype, np.integer):
            raise ValueError("Explicit nsamp indices must be integers")
        if np.any(subset_matrix < 0) or np.any(subset_matrix >= n):
            raise ValueError("Explicit nsamp indices are outside the complete-case data")
        if any(np.unique(row).size != row.size for row in subset_matrix):
            raise ValueError("Each explicit subset row must contain distinct indices")
        subset_list = [row.copy() for row in subset_matrix]
        nsamp = len(subset_list)
    if len(subset_list) == 0:
        raise ValueError("nsamp must request at least one start")

    best = None
    fullsol = np.full(nsamp, np.nan)
    failed = 0
    for start, subset in enumerate(subset_list):
        try:
            candidate = _fit_start(response, predictors, design, subset, h,
                                   restriction, mixt, equalweights, commonslope,
                                   cwm, max_iter, reftol, rng)
            fullsol[start] = candidate[0]
            if best is None or candidate[0] > best[0]:
                best = candidate
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            failed += 1
    if best is None:
        raise ValueError("No valid regression-clustering start; increase nsamp or inspect the data")

    obj, beta, variances, proportions, means_x, covs_x, state, subset, converged, iterations, history = best
    _, labels, retained, R, post, logjoint, mixture_log = state
    labels = labels.copy()
    labels[labels >= 0] = labels[labels >= 0]
    trimmed = np.setdiff1d(np.arange(n), retained)
    labels[trimmed] = -1
    post = post.copy()
    post[trimmed] = 0
    out_labels = np.full(complete.size, -3, dtype=int)
    out_labels[units] = labels
    out_post = np.zeros((complete.size, k))
    out_post[units] = post
    sizes = np.bincount(labels[labels >= 0], minlength=k)

    coefficients = beta.copy()
    variance_correction = normal_consistency(h / n)
    n_parameters = (r + k - 1 if commonslope and intercept else
                    r if commonslope else k * r)
    n_parameters += (0 if equalweights else k - 1)
    n_parameters += (k - 1) * (1 - 1 / restriction[0]) + 1
    if cwm:
        n_parameters += k * q * (q - 1) / 2 + (k * q - 1) * (1 - 1 / restriction[1]) + 1
    penalty = n_parameters * np.log(h)
    result = Result(method="tclustreg", bopt=coefficients,
                    sigma2opt=variances, sigma2opt_corr=variances * variance_correction,
                    idx=out_labels, postprobopt=out_post,
                    siz=np.array([[j, np.sum(out_labels == j),
                                   100 * np.sum(out_labels == j) / complete.size]
                                  for j in range(-2, k)], dtype=float),
                    obj=float(obj), fullsol=fullsol, h=h, NlogL=float(-2 * np.max(logjoint[retained], axis=1).sum()),
                    NlogLmixt=float(-2 * mixture_log[retained].sum()) if mixt > 0 else np.nan,
                    converged=bool(converged), iterations=iterations,
                    objective_history=history, bs=subset.reshape(k, r),
                    outliers=units[trimmed], complete_units=units,
                    failed_starts=failed, mixt=mixt, equalweights=equalweights,
                    commonslope=commonslope, alphaLik=alphaLik, alphaX=alphaX,
                    restrfact=restriction, variance_correction=variance_correction,
                    class_name="tclustreg")
    if cwm:
        result.update(muXopt=means_x, sigmaXopt=np.moveaxis(covs_x, 0, 2))
    if mixt > 0:
        result["MIXMIX"] = -2 * float(mixture_log[retained].sum()) + penalty
        result["MIXCLA"] = -2 * float(np.max(logjoint[retained], axis=1).sum()) + penalty
    else:
        result["CLACLA"] = -2 * float(obj) + penalty
    result["class"] = "tclustreg"
    return result
