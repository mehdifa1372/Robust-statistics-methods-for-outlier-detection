"""Evaluate and calibrate robust loss, score, derivative, and weight functions."""
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

from ._common import Result, integer
from ._hyp import calibration as hyp_calibration, evaluate as hyp_evaluate
from ._loss_calibration import calibrate, tune
from ._loss_families import evaluate
from .PDc import PDc
from .PDbdp import PDbdp
from .PDeff import PDeff


_FAMILIES = {
    "TB": ("TB", "bisquare"), "BIWEIGHT": ("TB", "bisquare"),
    "OPT": ("OPT", "optimal"), "OPTIMAL": ("OPT", "optimal"),
    "HYP": ("HYP", "hyperbolic"), "HYPERBOLIC": ("HYP", "hyperbolic"),
    "HA": ("HA", "hampel"), "HAMPEL": ("HA", "hampel"),
    "HU": ("HU", "huber"), "HUBER": ("HU", "huber"),
    "PD": ("PD", "mdpd"), "MDPD": ("PD", "mdpd"),
    "AS": ("AS", "AS"),
}


def RhoPsiWei(u, v, *, bdp=None, eff=None, c=None, rhofunc="TB",
              rhofuncparam=None):
    """Return loss functions and their tuning constants for one loss family.

    Exactly one of ``bdp``, ``eff``, or ``c`` may be supplied. When none is
    supplied, ``bdp=0.5`` is used. ``rhofuncparam`` sets Hampel breakpoints or
    hyperbolic shape parameters. Passing an empty ``u`` returns calibration
    details with empty function-value arrays.
    """
    v = integer(v, "v")
    if not isinstance(rhofunc, str) or rhofunc.upper() not in _FAMILIES:
        raise ValueError("rhofunc must identify TB, OPT, HYP, HA, HU, PD, or AS")
    family, class_name = _FAMILIES[rhofunc.upper()]
    specified = sum(value is not None for value in (bdp, eff, c))
    if specified > 1:
        raise ValueError("Supply only one of bdp, eff, or c")
    scalar_options = {}
    for name, value in (("bdp", bdp), ("eff", eff), ("c", c)):
        if value is None:
            scalar_options[name] = None
            continue
        option = np.asarray(value, dtype=float)
        if option.ndim != 0 or not np.isfinite(option):
            raise ValueError(f"{name} must be a finite scalar")
        scalar_options[name] = float(option)
    bdp, eff, c = scalar_options["bdp"], scalar_options["eff"], scalar_options["c"]
    if specified == 0:
        bdp = 0.5
    if v != 1 and family not in {"TB", "OPT"}:
        raise NotImplementedError("v greater than one is supported for TB and OPT only")

    if family == "HA":
        params = np.asarray((2.0, 4.0, 8.0) if rhofuncparam is None else rhofuncparam,
                            dtype=float).reshape(-1)
        if params.size != 3 or not np.isfinite(params).all() or not (0 < params[0] <= params[1] < params[2]):
            raise ValueError("Hampel rhofuncparam must contain breakpoints 0 < a <= b < c")
        calibration_params = tuple(params)
    elif family == "HYP":
        params = np.asarray([4.5] if rhofuncparam is None else rhofuncparam,
                            dtype=float).reshape(-1)
        if params.size not in (1, 4) or not np.isfinite(params).all():
            raise ValueError("Hyperbolic rhofuncparam must be k or [k, A, B, d]")
        if params[0] <= 1:
            raise ValueError("Hyperbolic k must be greater than 1")
        calibration_params = (float(params[0]),)
    else:
        if rhofuncparam is not None:
            raise ValueError(f"rhofuncparam is only used by HA and HYP")
        params = np.empty(0)
        calibration_params = ()

    if family == "PD":
        if c is None:
            c = float(PDbdp(bdp)) if bdp is not None else float(PDeff(eff))
        bdp_eff = PDc(c)
        bdp_value, eff_value = float(bdp_eff.bdp), float(bdp_eff.eff)
    elif family == "HYP" and params.size == 4:
        if c is None:
            raise ValueError("Custom HYP [k, A, B, d] requires c")
        c = float(c)
        tuning = (c, *params)
        rho_limit = float(hyp_evaluate(np.inf, tuning, "rho"))
        rho_mean = 2 * quad(lambda x: float(hyp_evaluate(x, tuning, "rho")) * norm.pdf(x), 0, np.inf)[0]
        psi_sq = 2 * quad(lambda x: float(hyp_evaluate(x, tuning, "psi"))**2 * norm.pdf(x), 0, np.inf)[0]
        psi_der = 2 * quad(lambda x: float(hyp_evaluate(x, tuning, "psider")) * norm.pdf(x), 0, np.inf)[0]
        bdp_value = rho_mean / rho_limit
        eff_value = psi_der**2 / psi_sq
    else:
        if c is None:
            target, kind = (bdp, "bdp") if bdp is not None else (eff, "eff")
            c = tune(target, v, family, kind, param=calibration_params)
        if family == "HYP":
            bdp_value, eff_value, *_ = hyp_calibration(float(c), float(params[0]))
        else:
            calibrated = calibrate(c, v, family, param=calibration_params)
            bdp_value, eff_value = float(calibrated.bdp), float(calibrated.eff)

    c = float(c)
    if family == "HA":
        tuning = (c, *params)
        c1 = np.asarray(tuning, dtype=float)
    elif family == "HYP":
        if params.size == 4:
            tuning = (c, *params)
        else:
            _, _, A, B, d = hyp_calibration(c, float(params[0]))
            tuning = (c, float(params[0]), A, B, d)
        c1 = np.asarray(tuning, dtype=float)
    else:
        tuning = c
        c1 = np.asarray([c], dtype=float)

    if family == "HYP":
        rho_max = float(hyp_evaluate(np.inf, tuning, "rho"))
        kc1 = float(bdp_value * rho_max)
    else:
        rho_max = float(evaluate(np.inf, tuning, family, "rho"))
        kc1 = float(bdp_value * rho_max)

    values = np.asarray(u, dtype=float)
    if np.isinf(values).any() or np.isnan(values).any():
        raise ValueError("u must contain finite values")
    if values.ndim > 2:
        raise ValueError("u must be a vector or matrix")
    if values.size:
        if family == "HYP":
            functions = {name: hyp_evaluate(values, tuning, name)
                         for name in ("rho", "psi", "psider", "psix", "wei")}
        else:
            functions = {name: evaluate(values, tuning, family, name)
                         for name in ("rho", "psi", "psider", "psix", "wei")}
    else:
        functions = {name: np.empty(values.shape, dtype=float)
                     for name in ("rho", "psi", "psider", "psix", "wei")}
    return Result(**functions, **{"class": class_name}, bdp=bdp_value,
                  eff=eff_value, c1=c1, kc1=kc1)
