"""Compare regression cluster fits with information criteria."""

import numpy as np

from ._common import Result
from .tclustreg import tclustreg


def tclustregIC(y, X, *, kk=(1, 2, 3, 4, 5),
                cc=(1, 2, 4, 8, 16, 32, 64, 128),
                whichIC="ALL", alphaLik=0.0, alphaX=0.0, intercept=True,
                equalweights=False, nsamp=100, refsteps=10,
                reftol=1e-7, commonslope=False, random_state=None):
    """Compute classification and mixture BIC over group counts and restrictions."""
    kk_values = np.atleast_1d(kk).astype(int)
    cc_values = np.atleast_1d(cc).astype(float)
    if (kk_values.size == 0 or np.any(kk_values < 1)
            or np.unique(kk_values).size != kk_values.size):
        raise ValueError("kk must contain distinct positive cluster counts")
    if cc_values.size == 0 or not np.isfinite(cc_values).all() or np.any(cc_values < 1):
        raise ValueError("cc must contain finite restriction factors >= 1")
    if whichIC not in {"ALL", "MIXMIX", "MIXCLA", "CLACLA"}:
        raise ValueError("whichIC must be ALL, MIXMIX, MIXCLA, or CLACLA")
    nsamp = integer(nsamp, "nsamp", minimum=1)
    requested = (["MIXMIX", "MIXCLA", "CLACLA"] if whichIC == "ALL"
                 else [whichIC])
    criteria = {name: np.full((kk_values.size, cc_values.size), np.nan)
                for name in requested}
    want_mix = any(name in criteria for name in ("MIXMIX", "MIXCLA"))
    want_class = "CLACLA" in criteria
    idx_mix = [[None for _ in cc_values] for _ in kk_values] if want_mix else None
    idx_class = [[None for _ in cc_values] for _ in kk_values] if want_class else None
    rng = (random_state if isinstance(random_state, np.random.Generator)
           else np.random.default_rng(random_state))
    for i, groups in enumerate(kk_values):
        for j, restriction in enumerate(cc_values):
            common_options = dict(
                intercept=intercept, equalweights=equalweights, nsamp=nsamp,
                refsteps=refsteps, reftol=reftol, commonslope=commonslope,
                random_state=rng,
            )
            mix_fit = (tclustreg(
                y, X, int(groups), float(restriction), alphaLik, alphaX,
                mixt=2, **common_options,
            ) if want_mix else None)
            class_fit = (tclustreg(
                y, X, int(groups), float(restriction), alphaLik, alphaX,
                mixt=0, **common_options,
            ) if want_class else None)
            if "MIXMIX" in criteria:
                criteria["MIXMIX"][i, j] = mix_fit.MIXMIX
            if "MIXCLA" in criteria:
                criteria["MIXCLA"][i, j] = mix_fit.MIXCLA
            if "CLACLA" in criteria:
                criteria["CLACLA"][i, j] = class_fit.CLACLA
            if idx_mix is not None:
                idx_mix[i][j] = mix_fit.idx.copy()
            if idx_class is not None:
                idx_class[i][j] = class_fit.idx.copy()
    result = Result(method="tclustregIC", kk=kk_values, cc=cc_values,
                    alphaLik=float(alphaLik), alphaX=float(alphaX))
    result.update(criteria)
    if idx_mix is not None:
        result["IDXMIX"] = tuple(tuple(row) for row in idx_mix)
    if idx_class is not None:
        result["IDXCLA"] = tuple(tuple(row) for row in idx_class)
    return result
