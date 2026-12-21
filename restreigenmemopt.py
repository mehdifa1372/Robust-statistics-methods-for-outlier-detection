"""Apply a joint eigenvalue-ratio restriction with bounded memory use."""

import numpy as np

from .restreigen import restreigen


def restreigenmemopt(eigenvalues, niini, restr, tol=1e-8, userepmat=None):
    """Return eigenvalues constrained to the requested global ratio.

    ``userepmat`` is accepted as a selector for array-expansion strategies;
    NumPy handles those operations internally, so the selector does not alter
    the result.
    """
    tolerance = float(tol)
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tol must be finite and positive")
    if userepmat is not None:
        try:
            selector = float(userepmat)
        except (TypeError, ValueError):
            raise ValueError("userepmat must be 0, 1, or 2") from None
        if (isinstance(userepmat, (bool, np.bool_))
                or not np.isscalar(userepmat) or not np.isfinite(selector)
                or int(selector) != selector or int(selector) not in (0, 1, 2)):
            raise ValueError("userepmat must be 0, 1, or 2")
    return restreigen(eigenvalues, niini, restr)
