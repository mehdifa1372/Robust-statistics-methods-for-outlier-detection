"""Generate component shape spectra with specified ratio limits."""
import numpy as np

from ._common import integer
from .genSigmaGPCM import _exact_shapes


def restrshapeExact(k, v, shw, shb, *, random_state=None):
    """Return a positive ``v x k`` shape matrix with geometric-mean-one columns.

    ``shw`` bounds and targets the largest within-column ratio, while ``shb``
    controls the corresponding across-column row ratio. The randomized
    projection follows FSDA's iterative restriction procedure.
    """
    k = integer(k, "k")
    v = integer(v, "v")
    shw, shb = float(shw), float(shb)
    if not np.isfinite(shw) or not np.isfinite(shb) or shw < 1 or shb < 1 or shb > shw:
        raise ValueError("shw and shb must satisfy shw >= shb >= 1")
    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    return _exact_shapes(v, k, shw, shb, rng)
