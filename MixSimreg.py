"""Generate regression-mixture parameters at a requested overlap level."""
import numpy as np
from scipy.stats import norm

from ._common import Result, integer


def _target_region_probability(mu, variance, pi_i, mu_j, variance_j, pi_j):
    """Probability under i that component j has the larger normal density."""
    a = 0.5 / variance - 0.5 / variance_j
    b = mu_j / variance_j - mu / variance
    c = (np.log(pi_j) - 0.5 * np.log(variance_j) - mu_j**2 / (2 * variance_j)
         - np.log(pi_i) + 0.5 * np.log(variance) + mu**2 / (2 * variance))
    tolerance = 1e-12 * max(1.0, abs(a), abs(b), abs(c))

    def cdf_at(value):
        return norm.cdf((value - mu) / np.sqrt(variance))

    if abs(a) <= tolerance:
        if abs(b) <= tolerance:
            return float(c > 0)
        boundary = -c / b
        return float(1 - cdf_at(boundary) if b > 0 else cdf_at(boundary))
    discriminant = b * b - 4 * a * c
    if discriminant <= 0:
        return float(a > 0)
    root = np.sqrt(discriminant)
    left, right = sorted(((-b - root) / (2 * a), (-b + root) / (2 * a)))
    if a > 0:
        return float(cdf_at(left) + 1 - cdf_at(right))
    return float(cdf_at(right) - cdf_at(left))


def _overlap(pi, means, variances):
    k = pi.size
    omega = np.eye(k)
    for i in range(k - 1):
        for j in range(i + 1, k):
            omega[i, j] = _target_region_probability(means[i], variances[i], pi[i],
                                                      means[j], variances[j], pi[j])
            omega[j, i] = _target_region_probability(means[j], variances[j], pi[j],
                                                      means[i], variances[i], pi[i])
    # Pair overlaps combine both directional misclassification probabilities.
    pairwise = np.asarray([omega[i, j] + omega[j, i]
                           for i in range(k - 1) for j in range(i + 1, k)])
    return omega, pairwise


def MixSimreg(k, p, *, BarOmega=None, MaxOmega=0.15, hom=False,
              restrfactor=8.0, PiLow=0.1, Xdistrib=None, betadistrib=None,
              random_state=None, tol=1e-3, max_iter=100):
    """Generate regression-mixture parameters and centroid overlap summaries.

    ``p`` counts the intercept when ``Xdistrib.intercept`` is true. The
    returned ``S`` variances are scaled so the average overlap matches
    ``BarOmega`` when supplied, otherwise the maximum overlap is targeted at
    ``MaxOmega``. Overlap is computed analytically for component response
    distributions at their predictor centroids. This numerical generator
    omits the upstream graphical output and alternative overlap dispersion
    target.
    """
    k, p = integer(k, "k", 2), integer(p, "p")
    if not isinstance(hom, (bool, np.bool_)):
        raise ValueError("hom must be boolean")
    restrfactor, PiLow, tol = float(restrfactor), float(PiLow), float(tol)
    if not np.isfinite(restrfactor) or restrfactor < 1:
        raise ValueError("restrfactor must be finite and at least one")
    if not np.isfinite(PiLow) or PiLow < 0 or PiLow >= 1 / k:
        raise ValueError("PiLow must satisfy 0 <= PiLow < 1/k")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be positive and finite")
    max_iter = integer(max_iter, "max_iter")
    if BarOmega is not None:
        target, metric = float(BarOmega), "average"
    else:
        target, metric = float(MaxOmega), "maximum"
    if not np.isfinite(target) or not 0 < target < 1:
        raise ValueError("overlap target must lie in (0, 1)")

    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    pi = None
    for _ in range(10000):
        candidate = rng.dirichlet(np.ones(k))
        if np.min(candidate) >= PiLow:
            pi = candidate
            break
    if pi is None:
        raise ValueError("Could not draw mixture proportions satisfying PiLow")

    xspec = {} if Xdistrib is None else dict(Xdistrib)
    intercept = xspec.get("intercept", True)
    if not isinstance(intercept, (bool, np.bool_)):
        raise ValueError("Xdistrib.intercept must be boolean")
    q = p - int(intercept)
    if q < 0:
        raise ValueError("p must include the requested intercept")
    xtype = str(xspec.get("type", "uniform")).lower()
    if xtype not in {"uniform", "normal", "halfnormal", "user"}:
        raise ValueError("Unsupported Xdistrib.type")

    def array_parameter(spec, name, default):
        value = np.asarray(spec.get(name, default), dtype=float)
        if value.ndim == 0:
            value = np.full((q, k), float(value))
        elif value.shape == (q,):
            value = np.repeat(value[:, None], k, axis=1)
        if value.shape != (q, k) or not np.isfinite(value).all():
            raise ValueError(f"{name} must be scalar or have shape ({q}, {k})")
        return value

    if xtype == "uniform":
        lower = array_parameter(xspec, "a", 0.0)
        upper = array_parameter(xspec, "b", 1.0)
        if np.any(upper <= lower):
            raise ValueError("Xdistrib.b must exceed Xdistrib.a")
        barx = (lower + upper) / 2
    elif xtype == "normal":
        barx = array_parameter(xspec, "mu", 0.0)
    elif xtype == "halfnormal":
        barx = array_parameter(xspec, "sigma", 1.0) * np.sqrt(2 / np.pi)
    else:
        barx = np.asarray(xspec.get("BarX"), dtype=float)
        if barx.shape != (q, k) or not np.isfinite(barx).all():
            raise ValueError(f"User Xdistrib requires BarX with shape ({q}, {k})")
    design_means = np.vstack((np.ones(k), barx)) if intercept else barx

    bspec = {} if betadistrib is None else dict(betadistrib)
    btype = str(bspec.get("type", "normal")).lower()
    if btype == "normal":
        beta = rng.normal(float(bspec.get("mu", 0.0)), float(bspec.get("sigma", 1.0)), (p, k))
    elif btype == "halfnormal":
        beta = np.abs(rng.normal(0.0, float(bspec.get("sigma", 1.0)), (p, k)))
    elif btype == "uniform":
        a, b = float(bspec.get("a", 0.0)), float(bspec.get("b", 1.0))
        if b <= a:
            raise ValueError("betadistrib.b must exceed betadistrib.a")
        beta = rng.uniform(a, b, (p, k))
    elif btype == "user":
        beta = np.asarray(bspec.get("Beta"), dtype=float)
        if beta.shape != (p, k) or not np.isfinite(beta).all():
            raise ValueError(f"User betadistrib requires Beta with shape ({p}, {k})")
    else:
        raise ValueError("betadistrib.type must be normal, halfnormal, uniform, or user")

    centroid_means = np.sum(beta * design_means, axis=0)
    base_variances = np.ones(k) if hom else np.exp(rng.uniform(0, np.log(restrfactor), size=k))
    base_variances /= np.exp(np.mean(np.log(base_variances)))
    lower_scale, upper_scale = 1e-8, 1e8
    best = None
    for _ in range(max_iter):
        scale = np.sqrt(lower_scale * upper_scale)
        omega, pairwise = _overlap(pi, centroid_means, base_variances * scale)
        observed = float(pairwise.mean() if metric == "average" else pairwise.max())
        best = (observed, scale, omega, pairwise)
        if abs(observed - target) <= tol:
            break
        if observed < target:
            lower_scale = scale
        else:
            upper_scale = scale
    observed, scale, omega, pairwise = best
    variances = base_variances * scale
    return Result(method="MixSimreg", Pi=pi, Beta=beta, S=variances,
                  OmegaMap=omega, BarOmega=float(pairwise.mean()),
                  MaxOmega=float(pairwise.max()),
                  StdOmega=float(pairwise.std(ddof=1)) if pairwise.size > 1 else 0.0,
                  Mu=centroid_means, Xdistrib={**xspec, "intercept": intercept,
                                                "type": xtype, "BarX": barx},
                  betadistrib={**bspec, "type": btype}, target=target,
                  target_metric=metric, target_reached=abs(observed - target) <= tol,
                  fail=int(abs(observed - target) > tol))
