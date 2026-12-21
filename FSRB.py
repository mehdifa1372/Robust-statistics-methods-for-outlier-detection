"""Run Bayesian regression Forward Search and summarize its residual path."""

import numpy as np

from ._common import Result
from .FSRBmdr import FSRBmdr
from .FSRcore import FSRcore


def FSRB(y, X, beta0=None, R=None, tau0=1e-6, n0=1, *, bsb=None,
         init=None, intercept=True, bsbsteps=None, bonflev=None):
    """Run Bayesian regression forward search with residual signal detection.

    ``bonflev`` is passed to the shared Forward Search signal detector.
    Bayesian path construction is provided by :func:`FSRBmdr`; plotting is
    omitted. Row indices use zero-based Python indexing.
    """
    path = FSRBmdr(y, X, beta0, R, tau0, n0, bsb=bsb, init=init,
                   intercept=intercept, bsbsteps=bsbsteps)
    n, p = path.BB.shape[0], path.BBayes.shape[1]-1
    inp = {"y": path._y, "X": path._X, "n": n, "p": p,
           "mdr": path.mdr, "init": int(path.mdr[0, 0]),
           "Un": path.Un, "bb": path.BB,
           "Bcoeff": path.BBayes, "S2": path.S2Bayes[:, :2]}
    detected = FSRcore(inp, options={"bonflev": bonflev})
    result = Result(**detected)
    result.update(mdr=path.mdr, Un=path.Un, BB=path.BB,
                  BBayes=path.BBayes, S2Bayes=path.S2Bayes,
                  beta=np.asarray(detected.beta).copy(),
                  bs=path.bs, class_="FSRB")
    result["class"] = "FSRB"
    return result
