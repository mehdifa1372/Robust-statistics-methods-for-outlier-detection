"""Generate labeled data from a mixture of regression hyperplanes."""
import warnings
import numpy as np
from scipy.stats import chi2

from ._common import integer


def simdatasetreg(n, Pi, Beta, S, Xdistrib=None, *, noisevars=0,
                  noiseunits=0, random_state=None):
    """Return ``(y, X, labels)`` from a Gaussian mixture regression model.

    ``Beta`` has coefficients in rows and components in columns. ``Xdistrib``
    accepts normal, half-normal, uniform, or user supplied predictors, with
    parameters that may vary by predictor and component. The intercept flag
    defaults to true. Component sizes follow one observation per component
    plus a multinomial draw for the remaining observations. Labels are
    zero-based; generated noise units use label -1. ``noisevars`` adds
    uniform predictors over the generated X range. Scalar ``noiseunits``
    generates uniform contamination screened for large residuals from every
    component. Structured contamination and response transformations are not
    implemented.
    """
    n = integer(n, "n")
    beta = np.asarray(Beta, dtype=float)
    if beta.ndim != 2 or not beta.size or not np.isfinite(beta).all():
        raise ValueError("Beta must be a finite coefficient-by-component matrix")
    p, k = beta.shape
    if k < 1 or n < k:
        raise ValueError("n must be at least the number of components")
    probabilities = np.asarray(Pi, dtype=float).reshape(-1)
    variances = np.asarray(S, dtype=float).reshape(-1)
    if probabilities.size != k or not np.isfinite(probabilities).all() or np.any(probabilities <= 0):
        raise ValueError("Pi must contain one positive finite probability per component")
    if not np.isclose(probabilities.sum(), 1.0, rtol=1e-10, atol=1e-12):
        raise ValueError("Pi must sum to one")
    if variances.size != k or not np.isfinite(variances).all() or np.any(variances <= 0):
        raise ValueError("S must contain one positive finite variance per component")
    if isinstance(noiseunits, (bool, np.bool_)):
        noiseunits = int(noiseunits)
    if noiseunits is None:
        nout = 0
    elif not np.isscalar(noiseunits):
        raise NotImplementedError("Only a scalar count of uniform noise units is supported")
    else:
        nout = integer(noiseunits, "noiseunits", minimum=0)
    if isinstance(noisevars, (bool, np.bool_)) or not np.isscalar(noisevars):
        raise NotImplementedError("Only an integer count of uniform noise predictors is supported")
    nnoise = integer(noisevars, "noisevars", minimum=0)
    specification = {} if Xdistrib is None else dict(Xdistrib)
    intercept = specification.get("intercept", True)
    if not isinstance(intercept, (bool, np.bool_)):
        raise ValueError("Xdistrib.intercept must be boolean")
    expected = p - int(intercept)
    if expected < 0:
        raise ValueError("Beta has fewer rows than the requested intercept requires")
    kind = str(specification.get("type", "uniform")).lower()
    if kind not in {"normal", "halfnormal", "uniform", "user"}:
        raise ValueError("Xdistrib.type must be normal, halfnormal, uniform, or user")
    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    counts = 1 + rng.multinomial(n - k, probabilities)
    predictors = np.empty((n, expected), dtype=float)
    labels = np.empty(n, dtype=int)

    def parameter(name, default):
        raw = np.asarray(specification.get(name, default), dtype=float)
        if raw.ndim == 0:
            raw = np.full((expected, k), float(raw))
        elif raw.shape == (expected,):
            raw = np.repeat(raw[:, None], k, axis=1)
        if raw.shape != (expected, k) or not np.isfinite(raw).all():
            raise ValueError(f"Xdistrib.{name} must be scalar or have shape ({expected}, {k})")
        return raw

    if kind == "normal":
        means = parameter("mu", np.zeros((expected, k)))
        scales = parameter("sigma", np.ones((expected, k)))
        if np.any(scales <= 0):
            raise ValueError("Xdistrib.sigma must be positive")
    elif kind == "halfnormal":
        means = np.zeros((expected, k))
        scales = parameter("sigma", np.ones((expected, k)))
        if np.any(scales <= 0):
            raise ValueError("Xdistrib.sigma must be positive")
    elif kind == "uniform":
        lower = parameter("a", np.zeros((expected, k)))
        upper = parameter("b", np.ones((expected, k)))
        if np.any(upper <= lower):
            raise ValueError("Xdistrib.b must exceed Xdistrib.a")
    else:
        user_values = np.asarray(specification.get("X"), dtype=float)
        if user_values.ndim != 2 or user_values.shape[1] != expected or user_values.shape[0] < n or not np.isfinite(user_values).all():
            raise ValueError(f"Xdistrib.X must be finite with at least {n} rows and {expected} columns")

    first = 0
    for group, count in enumerate(counts):
        last = first + int(count)
        size = int(count)
        if expected:
            if kind == "normal":
                predictors[first:last] = rng.normal(means[:, group], scales[:, group], size=(size, expected))
            elif kind == "halfnormal":
                predictors[first:last] = np.abs(rng.normal(0, scales[:, group], size=(size, expected)))
            elif kind == "uniform":
                predictors[first:last] = rng.uniform(lower[:, group], upper[:, group], size=(size, expected))
            else:
                predictors[first:last] = user_values[first:last]
        labels[first:last] = group
        first = last
    design = np.column_stack((np.ones(n), predictors)) if intercept else predictors
    response = np.sum(design * beta[:, labels].T, axis=1) + rng.normal(0, np.sqrt(variances[labels]))
    if nnoise:
        low, high = (float(predictors.min()), float(predictors.max())) if expected else (0.0, 1.0)
        noise = rng.uniform(low, high, size=(n, nnoise))
        predictors = np.column_stack((predictors, noise))
        design = np.column_stack((np.ones(n), predictors)) if intercept else predictors
    if nout:
        low = float(min(np.min(design), np.min(response)))
        high = float(max(np.max(design), np.max(response)))
        cutoff = float(np.sqrt(chi2.ppf(0.999, 1)))
        generated_x, generated_y = [], []
        for _ in range(nout):
            for _attempt in range(10000):
                xrow = rng.uniform(low, high, size=design.shape[1])
                if intercept:
                    xrow[0] = 1.0
                yrow = rng.uniform(low, high)
                standardized_residuals = np.abs(yrow - beta.T @ xrow[:p]) / np.sqrt(variances)
                if np.all(standardized_residuals >= cutoff):
                    generated_x.append(xrow)
                    generated_y.append(yrow)
                    break
        if len(generated_y) < nout:
            warnings.warn(
                f"Generated {len(generated_y)} of {nout} requested noise units",
                RuntimeWarning, stacklevel=2,
            )
        if generated_y:
            design = np.vstack((design, np.asarray(generated_x)))
            response = np.r_[response, generated_y]
            labels = np.r_[labels, np.full(len(generated_y), -1, dtype=int)]
    return response, design, labels
