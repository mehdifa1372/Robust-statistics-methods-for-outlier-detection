"""Compute confidence limits for a noncentrality parameter."""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2, f, ncf, nct, ncx2, t


def ncpci(x, fType, df, *, confLevel=0.95, prec=1e-6):
    """Invert a noncentral chi-square, F, or t CDF for its noncentrality.

    Parameters
    ----------
    x : float
        Observed chi-square, F, or t statistic.
    fType : {"X2", "F", "t"}
        Reference distribution.
    df : float or pair of floats
        Degrees of freedom. ``F`` requires numerator and denominator values.
    confLevel : float, default=0.95
        Confidence level between zero and one.
    prec : float, default=1e-6
        Absolute tolerance for root finding.

    Returns
    -------
    ndarray, shape (2,)
        Lower and upper confidence limits for the noncentrality parameter.
        A missing lower limit for chi-square or F is represented by NaN.
    """
    x = float(x)
    confidence = float(confLevel)
    tolerance = float(prec)
    if not np.isfinite(x):
        raise ValueError("x must be finite")
    if not np.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("confLevel must be between zero and one")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("prec must be finite and positive")

    kind = str(fType).upper()
    degrees = np.asarray(df, dtype=float).reshape(-1)
    if kind == "X2":
        if degrees.size != 1 or not np.isfinite(degrees[0]) or degrees[0] <= 0:
            raise ValueError("df must be a positive scalar for X2")
        if x < 0:
            raise ValueError("x must be nonnegative for X2")
        base_df = float(degrees[0])
        cdf = lambda lam: ncx2.cdf(x, base_df, lam)
        central = float(chi2.cdf(x, base_df))
        domain = (0.0, np.inf)
    elif kind == "F":
        if degrees.size != 2 or not np.isfinite(degrees).all() or np.any(degrees <= 0):
            raise ValueError("df must contain two positive values for F")
        if x < 0:
            raise ValueError("x must be nonnegative for F")
        dfn, dfd = map(float, degrees)
        cdf = lambda lam: ncf.cdf(x, dfn, dfd, lam)
        central = float(f.cdf(x, dfn, dfd))
        domain = (0.0, np.inf)
    elif kind == "T":
        if degrees.size != 1 or not np.isfinite(degrees[0]) or degrees[0] <= 0:
            raise ValueError("df must be a positive scalar for t")
        base_df = float(degrees[0])
        cdf = lambda lam: nct.cdf(x, base_df, lam)
        central = float(t.cdf(x, base_df))
        domain = (-np.inf, np.inf)
    else:
        raise ValueError("fType must be 'X2', 'F', or 't'")

    alpha = 1.0 - confidence
    targets = (1.0 - alpha / 2.0, alpha / 2.0)

    def solve(target):
        if kind != "T" and target >= central:
            return np.nan if target > central else 0.0
        if kind == "T":
            center = x
            width = max(1.0, abs(x))
            lo, hi = center - width, center + width
            for _ in range(100):
                if cdf(lo) >= target and cdf(hi) <= target:
                    break
                width *= 2
                lo, hi = center - width, center + width
            else:
                return np.nan
        else:
            lo, hi = domain[0], 1.0
            for _ in range(100):
                value = cdf(hi)
                if np.isfinite(value) and value <= target:
                    break
                hi *= 2
            else:
                return np.inf
        try:
            return float(brentq(lambda lam: cdf(lam) - target, lo, hi,
                                xtol=tolerance, rtol=4 * np.finfo(float).eps,
                                maxiter=1000))
        except (ValueError, RuntimeError, FloatingPointError):
            return np.nan

    return np.asarray([solve(targets[0]), solve(targets[1])], dtype=float)
