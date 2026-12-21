"""Monitor minimum density power divergence regression over tuning values."""

import numpy as np

from ._common import Result
from .LXS import LXS
from .PDbdp import PDbdp
from .PDc import PDc
from .mdpdR import mdpdR


def mdpdReda(y, X, *, tuningpar=None, alphaORbdp="alpha", modelfun=None,
             theta0=None, intercept=True, conflev=0.975, MaxIter=1000,
             TolX=1e-7):
    """Fit MDPD regression over a descending grid of alpha or breakdown values.

    ``tuningpar`` is interpreted as alpha when ``alphaORbdp="alpha"`` and as
    breakdown point when ``alphaORbdp="bdp"``. The default is alpha values
    from 1 to 0 in steps of 0.01. Each fit starts from the preceding solution;
    linear models start from an LTS estimate. Result matrices follow FSDA's
    orientation: ``Beta`` is coefficients by tuning value, ``RES`` and
    ``Outliers`` are observations by tuning value, and ``Fval`` contains
    [alpha, objective, exit flag]. Plotting is omitted.
    """
    if tuningpar is None:
        values = np.linspace(1.0, 0.0, 101)
    else:
        values = np.asarray(tuningpar, dtype=float)
        if values.ndim == 0:
            values = values.reshape(1)
    if (values.ndim != 1 or values.size == 0 or not np.isfinite(values).all()):
        raise ValueError("tuningpar must be a nonempty finite vector")
    values = np.sort(values)[::-1]
    if alphaORbdp == "alpha":
        alpha = values
        if np.any(alpha < 0) or np.any(alpha > 1):
            raise ValueError("alpha tuning values must lie in [0, 1]")
        bdp = np.asarray(PDc(alpha).bdp, dtype=float)
    elif alphaORbdp == "bdp":
        bdp = values
        if np.any(bdp < 0) or np.any(bdp > 0.5):
            raise ValueError("breakdown-point tuning values must lie in [0, 0.5]")
        alpha = np.asarray(PDbdp(bdp), dtype=float)
    else:
        raise ValueError("alphaORbdp must be 'alpha' or 'bdp'")
    if not isinstance(intercept, (bool, np.bool_)):
        raise ValueError("intercept must be True or False")
    if modelfun is not None and not callable(modelfun):
        raise ValueError("modelfun must be callable or None")

    response = np.asarray(y, dtype=float)
    if response.ndim == 2 and 1 in response.shape:
        response = response.reshape(-1)
    design = np.asarray(X, dtype=float)
    if design.ndim == 1:
        design = design[:, None]
    if response.ndim != 1 or design.ndim != 2 or design.shape[0] != response.size:
        raise ValueError("y must be a vector and X must have one row per response")
    valid = np.isfinite(response) & np.isfinite(design).all(axis=1)
    if not np.any(valid):
        raise ValueError("y and X contain no complete observations")

    if modelfun is None and theta0 is None:
        initial = LXS(response[valid], design[valid], lms=1, nsamp=1000,
                      intercept=intercept, conflev=conflev)
        start = np.r_[initial.beta, initial.scale]
    else:
        start = theta0

    fits = []
    for value in alpha:
        fit = mdpdR(response, design, float(value), modelfun=modelfun,
                    theta0=start, intercept=intercept, conflev=conflev,
                    MaxIter=MaxIter, TolX=TolX, yxsave=False)
        fits.append(fit)
        start = np.r_[fit.beta, fit.scale]

    n, count = response.size, len(fits)
    residuals = np.full((n, count), np.nan)
    outliers = np.zeros((n, count), dtype=bool)
    objective = np.zeros(count)
    exitflag = np.ones(count, dtype=int)
    for j, fit in enumerate(fits):
        residuals[fit.valid_rows, j] = fit.residuals
        outliers[fit.outliers, j] = True
        objective[j] = float(fit.get("objective", 0.0))
        exitflag[j] = int(fit.exitflag)
    return Result(
        method="mdpdReda", Beta=np.column_stack([fit.beta for fit in fits]),
        Scale=np.asarray([fit.scale for fit in fits]), RES=residuals,
        Outliers=outliers, conflev=float(conflev), alpha=alpha.copy(),
        bdp=bdp.copy(), y=response.copy(), X=design.copy(),
        Fval=np.column_stack((alpha, objective, exitflag)),
        converged=np.asarray([fit.converged for fit in fits], dtype=bool),
        exitflag=exitflag, fits=fits, class_name="MDPDReda",
        **{"class": "MDPDReda"},
    )
