"""Generate L'Ecuyer uniform or standard normal random numbers."""

import numpy as np
from scipy.special import ndtri

from ._common import integer


_M1 = 2_147_483_563
_M2 = 2_147_483_399


def _seed(value, name, upper):
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise ValueError(f"{name} must be an integer from 1 to {upper}")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an integer from 1 to {upper}") from None
    if not np.isfinite(number) or number != np.floor(number) or not 1 <= number <= upper:
        raise ValueError(f"{name} must be an integer from 1 to {upper}")
    return int(number)


def genr8next(n=1, distrib=0, s1=12345, s2=56789, *, return_state=False):
    """Return ``n`` pseudorandom values from the combined L'Ecuyer generator.

    ``distrib=0`` returns uniform values in (0, 1); ``distrib=1`` transforms
    them to standard normal values. Seeds are explicit, so calls are
    reproducible and independent. Set ``return_state=True`` to also receive
    the updated pair of seeds for a subsequent call.
    """
    n = integer(n, "n")
    if isinstance(distrib, (bool, np.bool_)):
        distrib = int(distrib)
    try:
        valid_distrib = np.isscalar(distrib) and np.isfinite(float(distrib)) and float(distrib).is_integer()
    except (TypeError, ValueError):
        valid_distrib = False
    if not valid_distrib or int(distrib) not in (0, 1):
        raise ValueError("distrib must be 0 (uniform) or 1 (standard normal)")
    if not isinstance(return_state, (bool, np.bool_)):
        raise ValueError("return_state must be True or False")
    s1 = _seed(s1, "s1", _M1 - 1)
    s2 = _seed(s2, "s2", _M2 - 1)
    values = np.empty(n, dtype=float)
    for i in range(n):
        k = s1 // 53668
        s1 = 40014 * (s1 - k * 53668) - k * 12211
        if s1 < 0:
            s1 += _M1
        k = s2 // 52774
        s2 = 40692 * (s2 - k * 52774) - k * 3791
        if s2 < 0:
            s2 += _M2
        z = s1 - s2
        if z < 1:
            z += _M1
        values[i] = z / _M1
    if int(distrib) == 1:
        values = ndtri(values)
    if return_state:
        return values, (s1, s2)
    return values
