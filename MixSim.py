"""Generate multivariate Gaussian mixtures at a requested overlap level."""

import numpy as np

from ._common import Result, integer
from .genSigmaGPCM import genSigmaGPCM
from .overlap import overlap
from .restreigen import restreigen


def _covariance_array(v, k, hom, sph, restrfactor, rng):
    model = ("EII" if hom else "VII") if sph else ("EEE" if hom else "VVV")
    covariances = genSigmaGPCM(v, k, {"pars": model}, random_state=rng)
    eigenvalues = np.empty((v, k))
    rotations = []
    for group in range(k):
        vals, vectors = np.linalg.eigh(covariances[:, :, group])
        eigenvalues[:, group] = vals
        rotations.append(vectors)
    eigenvalues = restreigen(eigenvalues, np.ones(k), restrfactor)
    return np.stack([(rotations[group] * eigenvalues[:, group]) @ rotations[group].T
                     for group in range(k)], axis=2)


def MixSim(k, v, *, BarOmega=None, MaxOmega=0.15, hom=False, sph=False,
           restrfactor=8.0, PiLow=0.1, tol=1e-3, lim=10000,
           max_iter=50, random_state=None):
    """Generate mixture proportions, means and covariances at a target overlap.

    One target, either ``BarOmega`` or ``MaxOmega``, is calibrated by changing
    the separation of randomly generated component means. The returned
    ``OmegaMap`` contains directional classification error probabilities.
    """
    k, v = integer(k, "k", minimum=2), integer(v, "v", minimum=1)
    if not isinstance(hom, (bool, np.bool_)) or not isinstance(sph, (bool, np.bool_)):
        raise ValueError("hom and sph must be boolean")
    restrfactor, PiLow, tol = float(restrfactor), float(PiLow), float(tol)
    if not np.isfinite(restrfactor) or restrfactor < 1:
        raise ValueError("restrfactor must be finite and at least one")
    if not np.isfinite(PiLow) or PiLow < 0 or PiLow >= 1 / k:
        raise ValueError("PiLow must satisfy 0 <= PiLow < 1/k")
    target = float(BarOmega if BarOmega is not None else MaxOmega)
    metric = "average" if BarOmega is not None else "maximum"
    if not np.isfinite(target) or not 0 < target < 1:
        raise ValueError("the overlap target must lie in (0, 1)")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")
    lim = integer(lim, "lim", minimum=1)
    max_iter = integer(max_iter, "max_iter", minimum=1)

    rng = (random_state if isinstance(random_state, np.random.Generator)
           else np.random.default_rng(random_state))
    proportions = None
    for _ in range(10000):
        candidate = rng.dirichlet(np.ones(k))
        if candidate.min() >= PiLow:
            proportions = candidate
            break
    if proportions is None:
        raise ValueError("Could not draw mixture proportions satisfying PiLow")

    covariances = _covariance_array(v, k, hom, sph, restrfactor, rng)
    base_means = rng.standard_normal((k, v))
    base_means -= base_means.mean(axis=0, keepdims=True)

    def evaluate(scale):
        means = base_means * scale
        omega, average, maximum, std, pair = overlap(
            k, v, proportions, means, covariances, tol=tol, lim=lim,
        )
        value = average if metric == "average" else maximum
        return value, means, omega, average, maximum, std, pair

    low, high = 0.0, 1.0
    best = evaluate(low)
    if best[0] > target:
        best = evaluate(high)
        for _ in range(60):
            if best[0] <= target:
                break
            high *= 2.0
            best = evaluate(high)
        if best[0] <= target:
            for _ in range(max_iter):
                middle = (low + high) / 2.0
                current = evaluate(middle)
                best = current
                if abs(current[0] - target) <= tol:
                    break
                if current[0] > target:
                    low = middle
                else:
                    high = middle

    value, means, omega, average, maximum, std, pair = best
    reached = abs(value - target) <= tol
    return Result(method="MixSim", Pi=proportions, Mu=means, S=covariances,
                  OmegaMap=omega, BarOmega=average, MaxOmega=maximum,
                  StdOmega=std, rcMax=pair, target=target,
                  target_metric=metric, target_reached=reached,
                  fail=int(not reached), hom=bool(hom), sph=bool(sph),
                  restrfactor=restrfactor)
