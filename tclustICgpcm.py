"""Compare trimmed Gaussian clustering solutions across GPCM restrictions."""

import numpy as np

from ._clustering import cluster_data, cluster_scores
from ._common import Result, controls, integer, warn_convergence
from .restrSigmaGPCM import restrSigmaGPCM


_GPCM_MODELS = {
    "VVE", "EVE", "VVV", "EVV", "VEE", "EEE", "VEV", "EEV",
    "VVI", "EVI", "VEI", "EEI", "VII", "EII",
}


def _gpcm_fit(Y, k, h, pars, cdet, shw, shb, *, nsamp, mixt,
              equalweights, max_iter, tol, rng):
    """Fit one GPCM clustering model by trimmed classification or EM updates."""
    n, p = Y.shape
    if n < k * (p + 1) or h < k * (p + 1):
        raise ValueError("Require at least k*(p+1) available and retained observations")
    if np.linalg.matrix_rank(Y - Y.mean(axis=0)) < p:
        raise ValueError("Y must have full affine rank")
    best = None
    failed = 0
    fullsol = np.full(nsamp, np.nan)
    pa = {"p": p, "K": k, "pars": pars, "cdet": cdet, "shw": shw,
          "shb": shb, "zerotol": 1e-12, "maxiterS": 50,
          "maxiterR": 50, "maxiterDSR": 5, "tol": min(tol, 1e-8)}
    for start in range(nsamp):
        seed = rng.choice(n, k * (p + 1), replace=False).reshape(k, p + 1)
        means = np.array([Y[rows].mean(axis=0) for rows in seed])
        covs = np.array([(Y[rows] - mu).T @ (Y[rows] - mu) / (p + 1)
                         for rows, mu in zip(seed, means)])
        covs += np.eye(p)[None, :, :] * (np.trace(covs, axis1=1, axis2=2).mean() * 1e-8 + 1e-10)
        weights = np.full(k, 1.0 / k)
        converged = False
        history = []
        try:
            sigma, _, _, _ = restrSigmaGPCM(np.moveaxis(covs, 0, 2), np.ones(k), pa)
            covs = np.moveaxis(sigma, 2, 0)
            state = cluster_scores(Y, means, covs, weights, h, mixt == 2, equalweights)
            history.append(state[0])
            for iteration in range(1, max_iter + 1):
                obj, _, _, R, _, _ = state
                sizes = R.sum(axis=0)
                if np.any(sizes <= 1e-10):
                    raise np.linalg.LinAlgError("Empty cluster")
                newmeans = R.T @ Y / sizes[:, None]
                newcovs = np.array([((Y - mu) * R[:, j, None]).T @ (Y - mu) / sizes[j]
                                    for j, mu in enumerate(newmeans)])
                newcovs += np.eye(p)[None, :, :] * (np.trace(newcovs, axis1=1, axis2=2).mean() * 1e-10 + 1e-12)
                sigma, _, _, _ = restrSigmaGPCM(np.moveaxis(newcovs, 0, 2), sizes, pa)
                newcovs = np.moveaxis(sigma, 2, 0)
                newweights = np.full(k, 1.0 / k) if equalweights else sizes / h
                newstate = cluster_scores(Y, newmeans, newcovs, newweights,
                                          h, mixt == 2, equalweights)
                if newstate[0] < obj - 1e-9 * max(1., abs(obj)):
                    break
                gain = newstate[0] - obj
                means, covs, weights, state = newmeans, newcovs, newweights, newstate
                history.append(state[0])
                if gain <= tol * max(1., abs(obj)):
                    converged = True
                    break
            if np.any(state[3].sum(axis=0) <= 1e-10):
                raise np.linalg.LinAlgError("Empty cluster")
            fullsol[start] = state[0]
            if best is None or state[0] > best[0]:
                best = (state[0], means.copy(), covs.copy(), weights.copy(), state,
                        seed.copy(), converged, iteration, np.asarray(history))
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            failed += 1
    if best is None:
        raise ValueError("No valid GPCM clustering solution; increase nsamp or relax constraints")
    obj, means, covs, weights, state, seed, converged, iterations, history = best
    _, labels, retained, R, post, logjoint = state
    labels = labels.copy()
    labels[np.setdiff1d(np.arange(n), retained)] = -1
    post = post.copy()
    post[labels < 0] = 0
    return Result(method="tclustICgpcm-fit", idx=labels, muopt=means,
                  sigmaopt=np.moveaxis(covs, 0, 2), weights=weights,
                  postprob=post, h=h, obj=obj, mixt=mixt,
                  converged=converged, iterations=iterations,
                  objective_history=history, fullsol=fullsol,
                  failed_starts=failed, logjoint=logjoint)


def _parameter_count(p, k, pars, equalweights):
    """Count free mean, weight, and covariance parameters for a GPCM model."""
    count = p * k + (0 if equalweights else k - 1)
    volume = 1 if pars[0] == "E" else k
    shape = 0 if pars[1] == "I" else (1 if pars[1] == "E" else (p - 1) * k)
    orientation = 0 if pars[2] == "I" else (
        p * (p - 1) / 2 if pars[2] == "E" else k * p * (p - 1) / 2
    )
    return count + volume + shape + orientation


def tclustICgpcm(Y, *, kk=(1, 2, 3, 4, 5), ccdet=(1, 2, 4, 8, 16),
                 ccshw=(1, 2, 4, 8, 16), pars="VVV", whichIC="ALL",
                 alpha=0.0, nsamp=100, equalweights=False, shb=None,
                 max_iter=100, tol=1e-7, random_state=None):
    """Compute GPCM mixture, integrated classification, and classification BIC.

    The criteria are evaluated over cluster counts, determinant-ratio limits,
    and within-component shape-ratio limits. Graphical and parallel controls are
    omitted. Labels use zero-based cluster ids and ``-1`` for trimmed rows.
    """
    Y, _, h = cluster_data(Y, 1, alpha)
    kk = np.atleast_1d(kk).astype(int)
    ccdet = np.atleast_1d(ccdet).astype(float)
    ccshw = np.atleast_1d(ccshw).astype(float)
    model = str(pars).upper()
    if model not in _GPCM_MODELS:
        raise ValueError(f"pars must be one of: {', '.join(sorted(_GPCM_MODELS))}")
    if kk.size == 0 or np.any(kk < 1) or np.unique(kk).size != kk.size:
        raise ValueError("kk must contain distinct positive cluster counts")
    for name, values in (("ccdet", ccdet), ("ccshw", ccshw)):
        if values.size == 0 or not np.isfinite(values).all() or np.any(values < 1):
            raise ValueError(f"{name} must contain finite values >= 1")
    if whichIC not in {"ALL", "MIXMIX", "MIXCLA", "CLACLA"}:
        raise ValueError("whichIC must be ALL, MIXMIX, MIXCLA, or CLACLA")
    nsamp = integer(nsamp, "nsamp")
    max_iter, tol = controls(max_iter, tol)
    if nsamp < 1:
        raise ValueError("nsamp must be at least one")
    shb = ccshw if shb is None else np.broadcast_to(np.asarray(shb, dtype=float), ccshw.shape)
    if not np.isfinite(shb).all() or np.any(shb < 1):
        raise ValueError("shb must be finite and >= 1")
    n, p = Y.shape
    shape = (kk.size, ccdet.size, ccshw.size)
    criteria = {name: np.full(shape, np.nan) for name in
                ("MIXMIX", "MIXCLA", "CLACLA") if whichIC == "ALL" or whichIC == name}
    idx_mix = np.empty(shape, dtype=object) if whichIC in {"ALL", "MIXMIX", "MIXCLA"} else None
    idx_class = np.empty(shape, dtype=object) if whichIC in {"ALL", "CLACLA"} else None
    rng = np.random.default_rng(random_state)

    for i, k in enumerate(kk):
        for d, determinant in enumerate(ccdet):
            for s, shw in enumerate(ccshw):
                cell = (i, d, s)
                penalty = _parameter_count(p, int(k), model, equalweights) * np.log(h)
                if idx_mix is not None:
                    fit = _gpcm_fit(Y, int(k), h, model, float(determinant), float(shw),
                                    float(shb[s]), nsamp=nsamp, mixt=2,
                                    equalweights=equalweights, max_iter=max_iter,
                                    tol=tol, rng=rng)
                    idx_mix[cell] = fit.idx.copy()
                    if "MIXMIX" in criteria:
                        criteria["MIXMIX"][cell] = -2 * fit.obj + penalty
                    if "MIXCLA" in criteria:
                        retained = np.flatnonzero(fit.idx >= 0)
                        class_loglik = np.max(fit.logjoint[retained], axis=1).sum()
                        criteria["MIXCLA"][cell] = -2 * class_loglik + penalty
                if idx_class is not None:
                    fit = _gpcm_fit(Y, int(k), h, model, float(determinant), float(shw),
                                    float(shb[s]), nsamp=nsamp, mixt=0,
                                    equalweights=equalweights, max_iter=max_iter,
                                    tol=tol, rng=rng)
                    idx_class[cell] = fit.idx.copy()
                    if "CLACLA" in criteria:
                        criteria["CLACLA"][cell] = -2 * fit.obj + penalty
    result = Result(method="tclustICgpcm", kk=kk, ccdet=ccdet, ccshw=ccshw,
                    shb=shb.copy(), pars=model, alpha=float(alpha), Y=Y.copy())
    result.update(criteria)
    if idx_mix is not None:
        result["IDXMIX"] = idx_mix
    if idx_class is not None:
        result["IDXCLA"] = idx_class
    return result
