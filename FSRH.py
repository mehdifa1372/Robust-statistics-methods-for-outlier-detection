"""Detect outliers with the heteroskedastic regression Forward Search."""
import numpy as np

from ._common import Result
from .FSRHmdr import FSRHmdr
from .FSRcore import FSRcore


def FSRH(y, X, Z, *, typeH="art", intercept=True, h=None, nsamp=1000,
         lms=1, init=None, bsb=None, bonflev=None, random_state=None,
         maxiter=200, tol=1e-7):
    """Run heteroskedastic Forward Search and detect outliers from its path.

    ``typeH`` selects the ART or Harvey variance model. ``Z`` may be a
    variance-predictor matrix or zero-based indices into ``X``. The result
    includes the minimum-deletion-residual path, subset transitions, fitted
    mean and variance coefficients, and the outlier signal from the standard
    Forward Search envelopes. Graphical controls are omitted.
    """
    path = FSRHmdr(y, X, Z, bsb=bsb, init=init, h=h, nsamp=nsamp,
                   lms=lms, typeH=typeH, intercept=intercept,
                   random_state=random_state, maxiter=maxiter, tol=tol)
    n, p = path.X.shape
    inp = {"y": path.y, "X": path.X, "n": n, "p": p,
           "mdr": path.mdr, "init": int(path.mdr[0, 0]),
           "Un": path.Un, "bb": path.BB,
           "Bcoeff": path.Bgls, "S2": path.S2[:, :2]}
    detected = FSRcore(inp, options={"bonflev": bonflev})
    step = detected.signal_step
    if step is None:
        gamma = path.Hetero[-1, 1:]
    else:
        gamma_row = int(step) - int(path.Hetero[0, 0])
        gamma = path.Hetero[np.clip(gamma_row, 0, len(path.Hetero)-1), 1:]
    result = Result(**detected)
    result.update(mdr=path.mdr, Un=path.Un, BB=path.BB,
                  beta=np.asarray(detected.beta).copy(), hetero=gamma.copy(),
                  hetero_path=path.Hetero, scale=float(detected.scale),
                  S2=path.S2, typeH=path.typeH, bs=path.bs,
                  rowIndex=path.rowIndex, class_="FSRH")
    result["class"] = "FSRH"
    return result
