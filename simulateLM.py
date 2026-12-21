"""Generate linear regression data with a requested signal-to-noise level."""
import numpy as np
from ._common import Result, integer


def simulateLM(n, *, R2=0.0, SNR=None, beta=None, SigmaX=None, nexpl=None,
               intercept=0.0, exactR2=False, pMSOM=0.0, pVIOM=0.0,
               shiftMSOMe=10.0, predxMSOM=None, shiftMSOMx=10.0,
               inflVIOMe=10.0, random_state=None):
    """Simulate a linear model, optionally adding mean-shift and variance outliers.

    Predictors and errors are generated from multivariate and univariate
    normal distributions. ``R2`` sets the population signal fraction;
    ``SNR`` sets the signal-to-noise ratio directly and takes precedence.
    Column indices in returned contamination metadata are zero-based.
    """
    n = integer(n, "n")
    if beta is not None:
        coefficients = np.asarray(beta, dtype=float).reshape(-1)
        p = coefficients.size
    elif SigmaX is not None:
        p = np.asarray(SigmaX).shape[0]
        coefficients = np.ones(p)
    else:
        p = 3 if nexpl is None else integer(nexpl, "nexpl")
        coefficients = np.ones(p)
    if p < 1 or not np.isfinite(coefficients).all():
        raise ValueError("beta must contain finite coefficients")
    if nexpl is not None and integer(nexpl, "nexpl") != p:
        raise ValueError("nexpl must match beta and SigmaX dimensions")
    covariance = np.eye(p) if SigmaX is None else np.asarray(SigmaX, dtype=float)
    if covariance.shape != (p, p) or not np.isfinite(covariance).all() or not np.allclose(covariance, covariance.T):
        raise ValueError("SigmaX must be a finite symmetric matrix matching beta")
    try:
        factor = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as exc:
        raise ValueError("SigmaX must be positive definite") from exc
    R2 = float(R2)
    intercept = float(intercept)
    if not np.isfinite(R2) or not 0 <= R2 < 1 or not np.isfinite(intercept):
        raise ValueError("R2 must lie in [0, 1) and intercept must be finite")
    if SNR is not None and (not np.isfinite(SNR) or float(SNR) <= 0):
        raise ValueError("SNR must be finite and positive")
    pMSOM, pVIOM = float(pMSOM), float(pVIOM)
    if not np.isfinite([pMSOM, pVIOM]).all() or min(pMSOM, pVIOM) < 0 or pMSOM + pVIOM > 1:
        raise ValueError("pMSOM and pVIOM must be nonnegative and sum to at most 1")
    if not np.isfinite(inflVIOMe) or inflVIOMe <= 0:
        raise ValueError("inflVIOMe must be finite and positive")

    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    X = rng.standard_normal((n, p)) @ factor.T
    signal = intercept + X @ coefficients
    signal_variance = float(coefficients @ covariance @ coefficients)
    if R2 == 0 and SNR is None:
        signal = np.full(n, intercept)
        signal_variance = 0.0
    if SNR is not None:
        error_variance = signal_variance / float(SNR)
    elif R2 > 0:
        error_variance = signal_variance * (1 - R2) / R2
    else:
        error_variance = 1.0
    errors = rng.standard_normal(n)
    if exactR2:
        design = np.column_stack((np.ones(n), X))
        if n <= design.shape[1]:
            raise ValueError("exactR2 requires more observations than fitted coefficients")
        q, _ = np.linalg.qr(design, mode="reduced")
        errors -= q @ (q.T @ errors)
        errors -= errors.mean()
        current = float(np.mean(errors**2))
        if current <= np.finfo(float).eps:
            raise ValueError("Unable to generate a nonzero residual vector for exactR2")
        if R2 == 0 and SNR is None:
            error_variance = 1.0
        else:
            model_var = float(np.var(signal, ddof=0))
            desired = model_var * (1 - R2) / R2 if SNR is None and R2 > 0 else error_variance
            error_variance = desired
        if error_variance == 0:
            raise ValueError("The selected signal has zero variance, so exactR2 is undefined")
        errors *= np.sqrt(error_variance / current)
    else:
        errors *= np.sqrt(error_variance)
    y = signal + errors

    out = Result(y=y, X=X, beta=coefficients, intercept=intercept,
                 vareps=error_variance, R2=R2)
    if pMSOM + pVIOM > 0:
        n_msom, n_viom = int(np.floor(n * pMSOM)), int(np.floor(n * pVIOM))
        msom = rng.choice(n, size=n_msom, replace=False)
        available = np.setdiff1d(np.arange(n), msom)
        viom = rng.choice(available, size=n_viom, replace=False)
        if predxMSOM is None:
            predictors = np.flatnonzero(coefficients)
        else:
            raw_predictors = np.asarray(predxMSOM)
            if raw_predictors.dtype == bool:
                if raw_predictors.shape != (p,):
                    raise ValueError("Boolean predxMSOM must have one value per predictor")
                predictors = np.flatnonzero(raw_predictors)
            else:
                predictors = raw_predictors.astype(int).reshape(-1)
        if np.any(predictors < 0) or np.any(predictors >= p) or np.unique(predictors).size != predictors.size:
            raise ValueError("predxMSOM must contain distinct zero-based predictor indices")
        Xc = X.copy()
        Xc[np.ix_(msom, predictors)] += float(shiftMSOMx)
        yc = y.copy()
        yc[msom] += float(shiftMSOMe)
        yc[viom] += errors[viom] * (np.sqrt(float(inflVIOMe)) - 1)
        contaminated = np.union1d(msom, viom)
        out.update(Xc=Xc, yc=yc, ind_clean=np.setdiff1d(np.arange(n), contaminated),
                   ind_MSOM=msom, ind_VIOM=viom)
    return out
