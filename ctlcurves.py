"""Calculate trimmed classification-likelihood curves over cluster counts."""

import numpy as np

from ._common import Result, integer
from .tclust import tclust


def ctlcurves(Y, *, alpha=np.arange(0.0, 0.101, 0.02), kk=(1, 2, 3, 4, 5),
              restrfactor=12.0, nsamp=100, mixt=0, equalweights=False,
              max_iter=100, tol=1e-7, bands=False, Ysave=True,
              random_state=None):
    """Compute trimmed classification log-likelihoods for a model grid.

    Returns the curve values and fitted parameters for each pair of cluster
    count and trimming level. ``bands=False`` computes the deterministic grid
    only; graphical output and bootstrap confidence bands are not implemented.
    """
    data = np.asarray(Y, dtype=float)
    if data.ndim != 2 or data.shape[1] == 0:
        raise ValueError("Y must be a nonempty two-dimensional data matrix")
    complete = np.isfinite(data).all(axis=1)
    units = np.flatnonzero(complete)
    data = data[complete]
    if data.shape[0] == 0:
        raise ValueError("Y contains no complete observations")
    levels = np.asarray(alpha, dtype=float).reshape(-1)
    if (levels.size == 0 or not np.isfinite(levels).all()
            or np.any((levels < 0) | (levels > 0.5))):
        raise ValueError("alpha must contain values in [0, 0.5]")
    groups = np.asarray(kk)
    if groups.ndim == 0:
        groups = groups.reshape(1)
    if (groups.ndim != 1 or groups.size == 0
            or not np.issubdtype(groups.dtype, np.number)
            or not np.isfinite(groups).all()
            or np.any(groups != np.floor(groups))):
        raise ValueError("kk must contain positive integer cluster counts")
    groups = groups.astype(int)
    if np.any(groups < 1) or np.unique(groups).size != groups.size:
        raise ValueError("kk must contain distinct positive cluster counts")
    if not isinstance(bands, (bool, np.bool_)) or bands:
        raise NotImplementedError("Only bands=False is supported")
    if not isinstance(Ysave, (bool, np.bool_)):
        raise ValueError("Ysave must be boolean")
    if mixt not in (0, 2):
        raise ValueError("mixt must be 0 or 2")
    nsamp = integer(nsamp, "nsamp", minimum=1)
    rng = (random_state if isinstance(random_state, np.random.Generator)
           else np.random.default_rng(random_state))

    curves = np.full((groups.size, levels.size), np.nan)
    means = [[None for _ in levels] for _ in groups]
    covariances = [[None for _ in levels] for _ in groups]
    proportions = [[None for _ in levels] for _ in groups]
    assignments = [[None for _ in levels] for _ in groups]
    fits = [[None for _ in levels] for _ in groups]
    for i, k in enumerate(groups):
        for j, trimming in enumerate(levels):
            fit = tclust(data, int(k), float(trimming), restrfactor,
                         nsamp=nsamp, mixt=mixt, equalweights=equalweights,
                         max_iter=max_iter, tol=tol, random_state=rng)
            curves[i, j] = fit.obj
            means[i][j] = fit.muopt.copy()
            covariances[i][j] = np.moveaxis(fit.sigmaopt, 0, 2).copy()
            proportions[i][j] = fit.weights.copy()
            labels = np.full(complete.size, -3, dtype=int)
            labels[units] = fit.idx
            assignments[i][j] = labels
            fits[i][j] = fit

    result = Result(method="ctlcurves", kk=groups, alpha=levels,
                    CTL=curves, Mu=tuple(tuple(row) for row in means),
                    Sigma=tuple(tuple(row) for row in covariances),
                    Pi=tuple(tuple(row) for row in proportions),
                    IDX=tuple(tuple(row) for row in assignments),
                    fits=tuple(tuple(row) for row in fits),
                    complete_units=units, bands=False, mixt=mixt,
                    equalweights=bool(equalweights), restrfactor=restrfactor)
    if Ysave:
        result["Y"] = np.asarray(Y, dtype=float).copy()
    return result
