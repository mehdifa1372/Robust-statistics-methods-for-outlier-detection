"""Return subset transitions and memberships for a time-series search."""

from ._timeseries_forward import time_series_path


def FSRtsbsb(y, bsb=0, *, model=None, init=None, bsbsteps=None,
             random_state=None):
    """Return ``(Un, BB)`` with zero-based observation indices."""
    path = time_series_path(y, bsb, model=model, init=init,
                            bsbsteps=bsbsteps, random_state=random_state)
    return path.Un, path.BB
