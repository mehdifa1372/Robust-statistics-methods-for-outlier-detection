"""Monitor minimum deletion residuals for time-series regression models."""

from ._timeseries_forward import time_series_path


def FSRtsmdr(y, bsb=0, *, model=None, init=None, bsbsteps=None,
             random_state=None):
    """Return the time-series Forward Search paths ``mdr, Un, BB, Bols, S2``.

    The model uses the fixed trend, seasonal, covariate, level-shift, and
    autoregressive design terms supported by :func:`LTSts`. Graphical output
    is omitted; unit indices are zero-based.
    """
    return time_series_path(y, bsb, model=model, init=init,
                            bsbsteps=bsbsteps, random_state=random_state)
