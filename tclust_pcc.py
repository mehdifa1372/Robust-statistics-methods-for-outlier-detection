"""Trimmed Gaussian clustering with common principal directions."""
import numpy as np

from ._clustering import cluster_data, cluster_scores, constrain
from ._common import Result, controls, integer, warn_convergence
from .restreigen import restreigen
from .restrcommonpc import restrcommonpc
from .subsets import subsets
from .tclust import tclust


def _constrain_common(covariances, sizes, restrfactor, cpc, cpcmajor, rng):
    if cpc == 0:
        return constrain(covariances, sizes, restrfactor), np.empty((covariances.shape[1], 0)), True
    common = restrcommonpc(covariances.transpose(1, 2, 0), sizes, cpc,
                           majoraxis=cpcmajor, random_state=rng)
    restricted = restreigen(common.Lambda_vk, sizes, restrfactor)
    output = np.empty_like(covariances)
    for j in range(len(sizes)):
        axes = common.U[:, :, j]
        output[j] = (axes * restricted[:, j]) @ axes.T
    return output, common.U[:, :cpc, 0].copy(), bool(common.info.feasible)


def tclust_pcc(Y, k, alpha=0.05, restrfactor=12.0, *, cpc=0,
               cpcmajor=False, nsamp=100, mixt=0, equalweights=False,
               max_iter=100, tol=1e-7, random_state=None):
    """Fit trimmed Gaussian clusters with optional shared principal axes.

    The leading ``cpc`` eigenvectors are shared across group covariance
    matrices. The default criterion chooses directions from the pooled
    scatter matrix. ``cpcmajor=True`` instead requires the single common axis
    to be dominant for every group and requires ``cpc=1``. A joint
    likelihood-optimal eigenvalue-ratio restriction is applied after the
    shared directions are estimated.

    Supports crisp classification (``mixt=0``), mixture likelihood
    (``mixt=2``), finite scalar eigenvalue restrictions, and numerical output.
    Determinant/GPCM restrictions, graphical summaries, and specialized
    starting-value options are not included.

    Parameters
    ----------
    Y : array_like, shape (n, p)
        Finite observations.
    k : int
        Number of clusters.
    alpha : float, default=0.05
        Fraction of observations to trim, in [0, 0.5].
    restrfactor : float, default=12
        Maximum ratio between restricted eigenvalues.
    cpc : int, default=0
        Number of shared leading principal directions, in [0, p-1].
    cpcmajor : bool, default=False
        Require the shared axis to be dominant in every group; only valid
        with ``cpc=1``.
    nsamp, mixt, equalweights, max_iter, tol, random_state
        Start count, likelihood mode, mixing-weight choice, iteration limit,
        convergence tolerance, and random source for the starts.

    Returns
    -------
    Result
        Cluster labels (0 through k-1; trimmed rows are -1), fitted means
        and covariances, common directions, and optimization diagnostics.
    """
    data, k, h = cluster_data(Y, k, alpha)
    n, p = data.shape
    cpc = integer(cpc, "cpc", 0)
    if cpc >= p:
        raise ValueError("cpc must be between 0 and p-1")
    if not isinstance(cpcmajor, (bool, np.bool_)):
        raise ValueError("cpcmajor must be boolean")
    if cpcmajor and cpc != 1:
        raise ValueError("cpcmajor=True requires cpc=1")
    nsamp = integer(nsamp, "nsamp")
    max_iter, tol = controls(max_iter, tol)
    restrfactor = float(restrfactor)
    if not np.isfinite(restrfactor) or restrfactor < 1:
        raise ValueError("restrfactor must be finite and at least 1")
    if mixt not in (0, 2):
        raise ValueError("mixt must be 0 or 2")
    if not isinstance(equalweights, (bool, np.bool_)):
        raise ValueError("equalweights must be boolean")
    if n < k * (p + 1) or h < k * (p + 1):
        raise ValueError("Require at least k*(p+1) available and retained observations")
    if np.linalg.matrix_rank(data - data.mean(axis=0)) < p:
        raise ValueError("Y must have full affine rank")

    if cpc == 0:
        fitted = tclust(data, k, alpha, restrfactor, nsamp=nsamp, mixt=mixt,
                        equalweights=equalweights, max_iter=max_iter, tol=tol,
                        random_state=random_state)
        fitted.method = "tclust_pcc"
        fitted.cpc = 0
        fitted.cpcmajor = False
        fitted.common_directions = np.empty((p, 0))
        fitted.common_axis_feasible = True
        return fitted

    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    starts, nstarts = subsets(nsamp, n, k * (p + 1), random_state=rng)
    fullsol = np.full(nstarts, np.nan)
    failed = nonconverged = 0
    best = None
    for start_index, start in enumerate(starts):
        seed = start.reshape(k, p + 1)
        means = np.asarray([data[rows].mean(axis=0) for rows in seed])
        covariances = np.asarray([
            (data[rows] - means[j]).T @ (data[rows] - means[j]) / (p + 1)
            for j, rows in enumerate(seed)
        ])
        weights = np.full(k, 1 / k)
        try:
            covariances, shared, feasible = _constrain_common(
                covariances, np.ones(k), restrfactor, cpc, cpcmajor, rng)
            state = cluster_scores(data, means, covariances, weights, h,
                                   mixt == 2, equalweights)
            converged = False
            iteration = 0
            history = [state[0]]
            for iteration in range(1, max_iter + 1):
                objective, _, _, responsibilities, _, _ = state
                sizes = responsibilities.sum(axis=0)
                if np.any(sizes <= 1e-10):
                    raise np.linalg.LinAlgError("Empty cluster")
                next_means = responsibilities.T @ data / sizes[:, None]
                next_covariances = np.asarray([
                    ((data - next_means[j]) * responsibilities[:, j, None]).T
                    @ (data - next_means[j]) / sizes[j]
                    for j in range(k)
                ])
                next_covariances, next_shared, next_feasible = _constrain_common(
                    next_covariances, sizes, restrfactor, cpc, cpcmajor, rng)
                next_weights = np.full(k, 1 / k) if equalweights else sizes / h
                next_state = cluster_scores(data, next_means, next_covariances,
                                            next_weights, h, mixt == 2, equalweights)
                if next_state[0] < objective - 1e-9 * max(1.0, abs(objective)):
                    break
                gain = next_state[0] - objective
                means, covariances, weights = next_means, next_covariances, next_weights
                shared, feasible, state = next_shared, next_feasible, next_state
                history.append(state[0])
                if gain <= tol * max(1.0, abs(objective)):
                    converged = True
                    break
            objective, _, retained, responsibilities, _, _ = state
            if np.any(responsibilities.sum(axis=0) <= 1e-10):
                raise np.linalg.LinAlgError("Empty cluster")
            if not converged:
                nonconverged += 1
            fullsol[start_index] = objective
            candidate = (objective, means.copy(), covariances.copy(), weights.copy(),
                         state, seed.copy(), converged, iteration,
                         np.asarray(history), shared.copy(), feasible)
            if best is None or objective > best[0]:
                best = candidate
        except (np.linalg.LinAlgError, ValueError):
            failed += 1

    if best is None:
        raise ValueError("No valid common-principal-component start; increase nsamp or reduce k")
    (objective, means, covariances, weights, state, seed, converged,
     iterations, history, shared, feasible) = best
    _, labels, retained, responsibilities, posterior, _ = state
    labels = labels.copy()
    posterior = posterior.copy()
    trimmed = np.setdiff1d(np.arange(n), retained)
    labels[trimmed] = -1
    posterior[trimmed] = 0
    warn_convergence(converged, "tclust_pcc")
    return Result(
        method="tclust_pcc", idx=labels, muopt=means, sigmaopt=covariances,
        weights=weights, postprob=posterior,
        cluster_mass=responsibilities.sum(axis=0),
        sizes=np.bincount(labels[labels >= 0], minlength=k), h=h,
        obj=float(objective), bs=seed, outliers=trimmed, mixt=mixt,
        equalweights=bool(equalweights), restrfactor=restrfactor,
        cpc=cpc, cpcmajor=bool(cpcmajor), common_directions=shared,
        common_axis_feasible=bool(feasible), converged=converged,
        iterations=iterations, objective_history=history, fullsol=fullsol,
        failed_starts=failed, notconver=nonconverged / max(nstarts, 1),
    )
