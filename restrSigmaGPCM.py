"""Apply volume, shape, and orientation constraints to GPCM covariances."""
import numpy as np

from ._common import integer
from .cpcE import cpcE
from .cpcV import cpcV
from .initR import initR
from .restrdeterGPCM import restrdeterGPCM
from .restrshapeGPCM import restrshapeGPCM


_MODELS = {
    "VVE", "EVE", "VVV", "EVV", "VEE", "EEE", "VEV", "EEV",
    "VVI", "EVI", "VEI", "EEI", "VII", "EII",
}


def restrSigmaGPCM(SigmaB, niini, pa):
    """Constrain component covariance matrices under a GPCM specification.

    Parameters
    ----------
    SigmaB : array-like, shape (p, p, k)
        Unconstrained component covariance matrices.
    niini : array-like, shape (k,)
        Component sizes or weights.
    pa : mapping or object
        Provides ``pars``, ``p``, ``K`` (or ``k``), ``cdet``, ``shw``,
        ``shb``, and optional iteration/tolerance settings.

    Returns
    -------
    tuple of ndarray
        ``(Sigma, lmd, OMG, GAM)``: constrained covariances, volume roots,
        orientations, and diagonal shape values.
    """
    def field(name, *alternatives, default=None):
        for key in (name,) + alternatives:
            if hasattr(pa, "get") and key in pa:
                return pa[key]
            if hasattr(pa, key):
                return getattr(pa, key)
        if default is not None:
            return default
        raise ValueError(f"pa must provide {name}")

    model = str(field("pars")).upper()
    if model not in _MODELS:
        raise ValueError(f"pars must be one of: {', '.join(sorted(_MODELS))}")
    p, k = integer(field("p"), "p"), integer(field("K", "k"), "K")
    covariance = np.asarray(SigmaB, dtype=float)
    sizes = np.asarray(niini, dtype=float).reshape(-1)
    if covariance.shape != (p, p, k) or sizes.shape != (k,):
        raise ValueError("SigmaB and niini must agree with pa.p and pa.K")
    if not np.isfinite(covariance).all() or not np.isfinite(sizes).all() or np.any(sizes < 0) or sizes.sum() <= 0:
        raise ValueError("SigmaB and niini must be finite, with nonnegative sizes and positive total")

    settings = dict(pa) if hasattr(pa, "items") else {
        name: getattr(pa, name) for name in (
            "p", "K", "pars", "cdet", "shw", "shb", "zerotol",
            "maxiterS", "maxiterR", "maxiterDSR", "tol"
        ) if hasattr(pa, name)
    }
    settings.update(p=p, K=k, pars=model)
    settings.setdefault("cdet", 1.0)
    settings.setdefault("shw", 1.0)
    settings.setdefault("shb", 1.0)
    settings.setdefault("zerotol", 1e-10)
    settings.setdefault("maxiterS", 5)
    settings.setdefault("maxiterR", 20)
    settings.setdefault("maxiterDSR", 20)
    settings.setdefault("tol", 1e-12)
    for key in ("cdet", "shw", "shb"):
        settings[key] = float(settings[key])
        if not np.isfinite(settings[key]) or settings[key] < 1:
            raise ValueError(f"{key} must be finite and at least one")
    if model[0] == "E":
        settings["cdet"] = 1.0
    if model[1] == "I":
        settings["shw"] = 1.0

    if model[2] == "E":
        lmd, OMG, omega2d = initR(covariance, sizes, settings)
        GAM = restrshapeGPCM(lmd, OMG, covariance, sizes, settings)
        lmd = restrdeterGPCM(GAM, OMG, covariance, sizes, settings)
    elif model[2] == "V":
        OMG = np.empty_like(covariance)
        for j in range(k):
            _, vectors = np.linalg.eigh((covariance[:, :, j] + covariance[:, :, j].T) / 2)
            OMG[:, :, j] = vectors[:, ::-1]
        omega2d = None
        lmd = np.ones(k)
        if model[0] == "V":
            for j in range(k):
                sign, logdet = np.linalg.slogdet(covariance[:, :, j])
                if sign <= 0:
                    raise ValueError("Variable volumes require positive definite covariance matrices")
                lmd[j] = np.exp(logdet / p)
        GAM = restrshapeGPCM(lmd, OMG, covariance, sizes, settings)
        lmd = restrdeterGPCM(GAM, OMG, covariance, sizes, settings)
    else:
        OMG = np.repeat(np.eye(p)[:, :, None], k, axis=2)
        omega2d = None
        lmd = np.ones(k)
        if model[0] == "V":
            for j in range(k):
                sign, logdet = np.linalg.slogdet(covariance[:, :, j])
                if sign <= 0:
                    raise ValueError("Variable volumes require positive definite covariance matrices")
                lmd[j] = np.exp(logdet / p)
        GAM = restrshapeGPCM(lmd, OMG, covariance, sizes, settings)
        lmd = restrdeterGPCM(GAM, OMG, covariance, sizes, settings)

    # Common rotations with a variable shape need the weighted scatter terms
    # used by the CPC update.
    if model in {"VVE", "EVE"}:
        wk_matrices = covariance * (sizes / sizes.sum())[None, None, :]
        wk = np.array([np.linalg.eigvalsh(wk_matrices[:, :, j]).max() for j in range(k)])

    iterations = integer(settings["maxiterDSR"], "maxiterDSR")
    tol = float(settings["tol"])
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")
    for _ in range(iterations):
        old_lmd, old_gam, old_omg = lmd.copy(), GAM.copy(), OMG.copy()
        if model in {"VVE", "EVE"}:
            OMG, omega2d = cpcV(lmd, GAM, omega2d, wk_matrices, wk, settings)
        elif model in {"VEE", "EEE"}:
            OMG, omega2d = cpcE(lmd, covariance, sizes, settings)
        GAM = restrshapeGPCM(lmd, OMG, covariance, sizes, settings)
        lmd = restrdeterGPCM(GAM, OMG, covariance, sizes, settings)
        changes = [
            np.linalg.norm(lmd - old_lmd) / max(np.linalg.norm(old_lmd), np.finfo(float).tiny),
            np.linalg.norm(GAM - old_gam) / max(np.linalg.norm(old_gam), np.finfo(float).tiny),
            np.linalg.norm(np.abs(OMG) - np.abs(old_omg)) / np.sqrt(p * k),
        ]
        if max(changes) <= tol:
            break

    if model[2] == "E":
        OMG = np.repeat(omega2d[:, :, None], k, axis=2)
    sigma = np.empty_like(covariance)
    if np.max(GAM) <= float(settings["zerotol"]):
        for j in range(k):
            sigma[:, :, j] = np.eye(p)
    else:
        for j in range(k):
            sigma[:, :, j] = lmd[j] * (OMG[:, :, j] * GAM[:, j]) @ OMG[:, :, j].T
            sigma[:, :, j] = (sigma[:, :, j] + sigma[:, :, j].T) / 2
    return sigma, lmd, OMG, GAM
