"""Compare trimmed clustering solutions with information criteria."""

import numpy as np

from ._clustering import cluster_data, cluster_scores
from ._common import Result, integer
from .tclust import tclust


def tclustIC(Y, *, kk=(1, 2, 3, 4, 5), cc=(1, 2, 4, 8, 16, 32, 64, 128),
             whichIC="ALL", alpha=0.0, nsamp=100, equalweights=False,
             max_iter=100, tol=1e-7, random_state=None):
    """Compute classification and mixture BIC criteria over ``kk`` and ``cc``.

    ``whichIC`` selects ``MIXMIX`` (mixture BIC), ``MIXCLA`` (ICL),
    ``CLACLA`` (classification BIC), or ``ALL``. The result contains each
    requested criterion as a ``len(kk)`` by ``len(cc)`` array and the matching
    label arrays as tuples of rows. Lower criterion values are preferred.

    Fits use the constrained Gaussian method and options supported by
    :func:`tclust`; graphical output and parallel-pool controls are omitted.
    """
    Y, _, _ = cluster_data(Y, 1, alpha)
    kk = np.atleast_1d(kk).astype(int)
    cc = np.atleast_1d(cc).astype(float)
    if kk.size == 0 or np.any(kk < 1) or np.unique(kk).size != kk.size:
        raise ValueError("kk must contain distinct positive cluster counts")
    if cc.size == 0 or not np.isfinite(cc).all() or np.any(cc < 1):
        raise ValueError("cc must contain finite restriction factors >= 1")
    if whichIC not in {"ALL", "MIXMIX", "MIXCLA", "CLACLA"}:
        raise ValueError("whichIC must be ALL, MIXMIX, MIXCLA, or CLACLA")
    nsamp = integer(nsamp, "nsamp")
    n, p = Y.shape
    want_mix = whichIC in {"ALL", "MIXMIX", "MIXCLA"}
    want_class = whichIC in {"ALL", "CLACLA"}
    names = [name for name, wanted in (("MIXMIX", whichIC in {"ALL", "MIXMIX"}),
                                        ("MIXCLA", whichIC in {"ALL", "MIXCLA"}),
                                        ("CLACLA", want_class)) if wanted]
    criteria = {name: np.full((kk.size, cc.size), np.nan) for name in names}
    idx_mix = [[None for _ in cc] for _ in kk] if want_mix else None
    idx_class = [[None for _ in cc] for _ in kk] if want_class else None

    for i, k in enumerate(kk):
        for j, restriction in enumerate(cc):
            if want_mix:
                mix_fit = tclust(Y, int(k), alpha, restriction, nsamp=nsamp,
                                 mixt=2, equalweights=equalweights,
                                 max_iter=max_iter, tol=tol, random_state=random_state)
                idx_mix[i][j] = mix_fit.idx.copy()
                h = int(mix_fit.h)
                n_parameters = p * k
                if not equalweights:
                    n_parameters += k - 1
                n_parameters += 0.5 * p * (p - 1) * k
                n_parameters += (p * k - 1) * (1.0 - 1.0 / restriction) + 1
                penalty = n_parameters * np.log(h)
                if "MIXMIX" in criteria:
                    criteria["MIXMIX"][i, j] = -2.0 * mix_fit.obj + penalty
                if "MIXCLA" in criteria:
                    _, _, _, _, _, logjoint = cluster_scores(
                        Y, mix_fit.muopt, mix_fit.sigmaopt, mix_fit.weights,
                        h, True, equalweights
                    )
                    mixture_retained = np.flatnonzero(mix_fit.idx >= 0)
                    class_loglik = np.max(logjoint[mixture_retained], axis=1).sum()
                    criteria["MIXCLA"][i, j] = -2.0 * class_loglik + penalty
            if want_class:
                class_fit = tclust(Y, int(k), alpha, restriction, nsamp=nsamp,
                                   mixt=0, equalweights=equalweights,
                                   max_iter=max_iter, tol=tol, random_state=random_state)
                idx_class[i][j] = class_fit.idx.copy()
                h = int(class_fit.h)
                n_parameters = p * k + (0 if equalweights else k - 1)
                n_parameters += 0.5 * p * (p - 1) * k
                n_parameters += (p * k - 1) * (1.0 - 1.0 / restriction) + 1
                criteria["CLACLA"][i, j] = -2.0 * class_fit.obj + n_parameters * np.log(h)

    result = Result(method="tclustIC", kk=kk, cc=cc, alpha=float(alpha), Y=Y.copy())
    result.update(criteria)
    if idx_mix is not None:
        result["IDXMIX"] = tuple(tuple(v for v in row) for row in idx_mix)
    if idx_class is not None:
        result["IDXCLA"] = tuple(tuple(v for v in row) for row in idx_class)
    return result
