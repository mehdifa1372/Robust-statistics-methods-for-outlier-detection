"""Generate random values from a Vervaat perpetuity distribution."""
import numpy as np

from ._common import integer
from .vervaatsim import vervaatsim
from .vervaatxdf import vervaatxdf


def vervaatrnd(betav=1, n=1, method=1, *, random_state=None):
    """Generate Vervaat perpetuity values by inverse interpolation or simulation.

    ``method=1`` inverts a numerically evaluated CDF. ``method=2`` uses the
    recursive rejection simulator. A mapping supplied as ``method`` selects
    method 2 and may contain ``steps`` and ``d`` settings.

    Parameters
    ----------
    betav : int, default=1
        Positive shape parameter.
    n : int, default=1
        Number of values to generate.
    method : {1, 2} or mapping, default=1
        Sampling procedure and optional recursive simulator settings.
    random_state : int or Generator, optional
        Controls random number generation.

    Returns
    -------
    ndarray
        Generated values, with shape ``(n,)``.
    """
    betav = integer(betav, "betav")
    n = integer(n, "n")
    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    if hasattr(method, "get"):
        steps = integer(method.get("steps", 1), "steps")
        d = float(method.get("d", -1))
        selected = 2
    else:
        selected = integer(method, "method")
        steps, d = 1, -1
    if selected == 2:
        return np.asarray([vervaatsim(betav, steps, d, random_state=rng) for _ in range(n)])
    if selected != 1:
        raise ValueError("method must be 1, 2, or a mapping of method-2 options")
    _, cdf, points = vervaatxdf(betav, 500, random_state=rng)
    valid = np.isfinite(cdf) & np.isfinite(points)
    cdf, points = cdf[valid], points[valid]
    cdf, unique = np.unique(cdf, return_index=True)
    points = points[unique]
    if cdf.size < 2:
        raise RuntimeError("The numerical CDF did not provide enough distinct values")
    order = np.argsort(cdf, kind="stable")
    cdf, points = cdf[order], points[order]
    uniforms = rng.random(n)
    values = np.interp(uniforms, cdf, points)
    below = uniforms < cdf[0]
    above = uniforms > cdf[-1]
    if np.any(below):
        slope = (points[1] - points[0]) / (cdf[1] - cdf[0])
        values[below] = points[0] + slope * (uniforms[below] - cdf[0])
    if np.any(above):
        slope = (points[-1] - points[-2]) / (cdf[-1] - cdf[-2])
        values[above] = points[-1] + slope * (uniforms[above] - cdf[-1])
    return values
