"""Estimate covariance matrices for robust regression coefficients."""
import numpy as np
from ._common import Result
from ._loss_calibration import tune
from ._loss_families import evaluate


def RobCov(X, scaledres, scaleest, *, intercept=True, eff=None, bdp=None,
           rhofunc="bisquare", rhofuncparam=None):
    """Return several asymptotic covariance estimates for robust regression.

    Supported losses are TB, HU, HA, AS, OPT, and PD. The default uses Tukey's
    bisquare loss at 95 percent nominal efficiency.
    """
    design = np.asarray(X, dtype=float)
    residuals = np.asarray(scaledres, dtype=float).reshape(-1)
    scaleest = float(scaleest)
    if design.ndim != 2 or design.shape[0] != residuals.size or not np.all(np.isfinite(design)):
        raise ValueError("X must be a finite matrix with one row per scaled residual")
    if not np.all(np.isfinite(residuals)) or not np.isfinite(scaleest) or scaleest <= 0:
        raise ValueError("scaledres must be finite and scaleest must be positive")
    if intercept:
        design = np.column_stack((np.ones(len(residuals)), design))
    n, p = design.shape
    if n <= p:
        raise ValueError("X must have more rows than columns")
    aliases = {"bisquare": "TB", "tb": "TB", "huber": "HU", "hu": "HU",
               "hampel": "HA", "ha": "HA", "as": "AS", "optimal": "OPT",
               "opt": "OPT", "mdpd": "PD", "pd": "PD",
               "hyperbolic": "HYP", "hyp": "HYP"}
    family = aliases.get(str(rhofunc).lower())
    if family is None:
        raise ValueError("Unsupported rhofunc")
    if bdp is not None and eff is not None:
        raise ValueError("Specify bdp or eff, not both")
    target = 0.95 if bdp is None and eff is None else (bdp if bdp is not None else eff)
    kind = "bdp" if bdp is not None else "eff"
    if family == "HA":
        params = tuple(np.asarray(rhofuncparam, dtype=float).reshape(-1)) if rhofuncparam is not None and np.asarray(rhofuncparam).size else (2., 4., 8.)
    elif family == "HYP":
        params = (4.5 if rhofuncparam is None else float(rhofuncparam),)
    else:
        params = (2., 4., 8.)
    if family == "HU" and bdp is not None:
        raise NotImplementedError("Huber loss has no positive breakdown-point calibration")
    c = tune(float(target), 1, family, kind, param=params)
    tuning = np.r_[c, params] if family in {"HA", "HYP"} else c
    psi = np.asarray(evaluate(residuals, tuning, family, "psi"), dtype=float)
    psider = np.asarray(evaluate(residuals, tuning, family, "psider"), dtype=float)
    weights = np.asarray(evaluate(residuals, tuning, family, "wei"), dtype=float)
    sumpsi2 = float(psi @ psi)
    sumpsider = float(psider.sum())
    if abs(sumpsider) <= np.finfo(float).eps:
        raise ValueError("Sum of score derivatives is too small for covariance estimation")
    xx = design.T @ design
    try:
        inv_xx = np.linalg.inv(xx)
    except np.linalg.LinAlgError as exc:
        raise ValueError("X must have full column rank") from exc
    vhat = (n / (n - p)) * n * scaleest**2 * sumpsi2 / sumpsider**2
    ksquare = (1 + (p / n) * np.var(psider) / (sumpsider / n)**2)**2
    kfactor = np.sqrt(ksquare)
    weighted_design = design * np.sqrt(weights)[:, None]
    xwx = weighted_design.T @ weighted_design
    mean_weight = float(np.mean(weights))
    if mean_weight <= 0:
        raise ValueError("The selected loss assigns zero weight to every observation")
    xwx /= mean_weight
    try:
        inv_xwx = np.linalg.inv(xwx)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Weighted design is rank deficient") from exc
    covrob = vhat * inv_xx
    covrob1 = ksquare * vhat * inv_xwx
    covrob2 = ksquare * vhat * inv_xx
    covrob3 = kfactor * (n / (n - p)) * scaleest**2 * (sumpsi2 / sumpsider) * inv_xwx
    covrob4 = (scaleest**2 / (n - p)) * sumpsi2 * (inv_xwx @ xx @ inv_xwx) / kfactor
    ahat = sumpsi2 / n
    bhat = sumpsider / n
    chat = float(psi @ residuals) / n
    q = 1 + (p / (2 * n)) * (ahat / (bhat * chat)) if bhat * chat != 0 else np.inf
    ratio = np.diag(covrob2) / np.diag(covrob)
    coeffvar = np.sqrt(max((np.sqrt(ratio[0]) - 1) * n / p, 0))
    covrobc = covrob if coeffvar > 4 else covrob2
    return Result(covrob=covrob, covrob1=covrob1, covrob2=covrob2,
                  covrob3=covrob3, covrob4=covrob4, covrobc=covrobc, q=q)
