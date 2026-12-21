"""Detect outliers with a time-series regression Forward Search."""

import numpy as np

from ._common import Result
from .FSRcore import FSRcore
from ._timeseries_forward import time_series_path


def FSRts(y, *, model=None, bsb=0, init=None, bsbsteps=None,
          bonflev=None, random_state=None):
    """Run the time-series Forward Search and signal outliers from its path.

    Uses the standard regression Forward Search signal detector. Graphical
    output is omitted; returned row indices refer to the original series and
    are zero-based.
    """
    # Signal detection needs subset membership at every step. Apply an
    # optional storage filter only after the detector has selected the fit.
    path = time_series_path(y, bsb, model=model, init=init,
                            bsbsteps=None, random_state=random_state)
    n, p = path.X.shape
    inp = {"y": path.y, "X": path.X, "n": n, "p": p,
           "mdr": path.mdr, "init": path.init,
           "Un": path.Un, "bb": path.BBclean,
           "Bcoeff": path.Bols, "S2": path.S2[:, :2]}
    signal = FSRcore(inp, options={"bonflev": bonflev})
    if bsbsteps is not None and not (np.isscalar(bsbsteps) and bsbsteps == 0):
        requested = np.asarray(bsbsteps, dtype=int).reshape(-1)
        keep = np.isin(path.Bols[:, 0].astype(int), requested)
        path.BB = path.BB[:, keep]
    if np.isscalar(signal.outliers) and np.isnan(signal.outliers):
        outliers = np.array([], dtype=int)
    else:
        outliers = np.asarray(signal.outliers, dtype=int).reshape(-1)
    original_outliers = path.rowIndex[outliers]
    weights = np.zeros(np.asarray(y).size, dtype=bool)
    weights[path.rowIndex] = True
    weights[original_outliers] = False
    result = Result(**signal)
    result.update(method="FSRts", outliers=original_outliers,
                  ListOut=original_outliers if original_outliers.size else np.nan,
                  n_outliers=int(original_outliers.size),
                  weights=weights, rowIndex=path.rowIndex,
                  mdr=path.mdr, Un=path.Un, BB=path.BB,
                  Bols=path.Bols, S2=path.S2, Exflag=path.Exflag,
                  beta=np.asarray(signal.beta).copy(),
                  scale=float(signal.scale), model=path.model,
                  y=path.y, X=path.X, class_="FSRts")
    result["class"] = "FSRts"
    return result
