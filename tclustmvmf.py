"""Trimmed clustering for directional observations using von Mises-Fisher models."""
from math import comb

import numpy as np
from scipy.special import logsumexp

from ._common import Result, integer
from .kappaFS import kappaFS
from .logvMFpdfFS import logvMFpdfFS
from .restrKappaFS import restrKappaFS
from .subsets import subsets
from .vMFlogC import vMFlogC


def _log_components(Y, directions, concentrations, sizes, h, equalweights,
                    noise, uniform_log_density):
    k = len(concentrations)
    columns = []
    for j in range(k):
        if not np.isfinite(concentrations[j]) or not np.isfinite(directions[j]).all():
            columns.append(np.full(len(Y), -np.inf))
        else:
            value = logvMFpdfFS(Y, directions[j], concentrations[j])
            if not equalweights:
                value = value + np.log(sizes[j] / h) if sizes[j] > 0 else np.full(len(Y), -np.inf)
            columns.append(value)
    if noise:
        noise_log = np.full(len(Y), uniform_log_density)
        if not equalweights:
            noise_log += np.log(sizes[-1] / h) if sizes[-1] > 0 else -np.inf
        columns.append(noise_log)
    return np.column_stack(columns)


def _assign(log_components, h, mixt, noise):
    labels = np.argmax(log_components, axis=1)
    maximum = log_components[np.arange(len(labels)), labels]
    if mixt == 2:
        log_mix = logsumexp(log_components, axis=1)
        order = np.argsort(-log_mix, kind="stable")
        probabilities = np.exp(log_components - log_mix[:, None])
    else:
        log_mix = logsumexp(log_components, axis=1)
        order = np.argsort(-maximum, kind="stable")
        probabilities = np.exp(log_components - log_mix[:, None])
    retained = order[:h]
    trimmed = order[h:]
    probabilities[trimmed] = 0.0
    if mixt == 0:
        probabilities[:] = 0.0
        probabilities[retained, labels[retained]] = 1.0
    return labels, retained, trimmed, probabilities, maximum, log_mix


def _objective(log_components, retained, mixt):
    if mixt == 0:
        return float(np.max(log_components[retained], axis=1).sum())
    return float(logsumexp(log_components[retained], axis=1).sum())


def tclustmvmf(Y, k, alpha=0.05, restrfactor=100.0, *, nsamp=None,
               refsteps=15, reftol=1e-6, equalweights=False, mixt=0,
               normalize=False, newtonsteps=2, noise=False,
               random_state=None, Ysave=False):
    """Fit trimmed von Mises-Fisher clusters to unit-direction data.

    The implementation supports crisp classification (``mixt=0``), crisp
    trimming with posterior-weighted parameter updates (``mixt=1``), and
    mixture-likelihood trimming (``mixt=2``). Each cluster concentration is
    constrained so their maximum-to-minimum ratio does not exceed
    ``restrfactor``. An optional uniform spherical noise component is
    available through ``noise=True``. The routine returns numerical results
    only; confidence-cap coordinates and plots are omitted.

    Parameters
    ----------
    Y : array_like, shape (n, p)
        Directional observations. Rows should be unit vectors.
    k : int
        Number of von Mises-Fisher clusters.
    alpha : float or int, default=0.05
        Fraction of observations to trim in [0, 0.5], or an integer count
        of observations to trim.
    restrfactor : float, default=100
        Maximum allowed ratio of cluster concentrations; must be at least 1.
    nsamp : int, default=min(300, nchoosek(n, k*(p+1)))
        Number of elemental starts. Zero enumerates all available starts.
    refsteps : int, default=15
        Maximum parameter refinement steps for each start.
    reftol : float, default=1e-6
        Relative assignment-change threshold for convergence.
    equalweights : bool, default=False
        Use equal cluster weights in assignment and likelihood calculations.
    mixt : {0, 1, 2}, default=0
        Crisp, crisp-trimmed mixture-update, or mixture-likelihood mode.
    normalize : bool, default=False
        Normalize each input row before fitting.
    newtonsteps : int, default=2
        Newton refinement steps used to estimate concentrations.
    noise : bool, default=False
        Include a uniform component on the sphere.
    random_state : int or numpy.random.Generator, optional
        Random source for elemental subsets.
    Ysave : bool, default=False
        Include the normalized fitting data in the result.

    Returns
    -------
    Result
        Assignments use labels ``0`` through ``k-1``; trimmed rows are ``-1``
        and, when enabled, uniform-noise rows are ``k``. Contains fitted mean
        directions, concentrations, posterior probabilities, objective and
        selected start information.
    """
    data = np.asarray(Y, dtype=float)
    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] < 2 or not np.isfinite(data).all():
        raise ValueError("Y must be a nonempty finite matrix with at least two columns")
    n, p = data.shape
    k = integer(k, "k")
    if k > n:
        raise ValueError("k cannot exceed the number of observations")
    alpha = float(alpha)
    if (not np.isfinite(alpha) or alpha < 0
            or (0.5 < alpha < 1)
            or (alpha >= 1 and alpha != np.floor(alpha))):
        raise ValueError("alpha must lie in [0, 0.5] or be a nonnegative integer trim count")
    h = n - int(np.floor(n * alpha) if alpha < 1 else np.floor(alpha))
    restrfactor = float(restrfactor)
    if not np.isfinite(restrfactor) or restrfactor < 1:
        raise ValueError("restrfactor must be finite and at least 1")
    if mixt not in (0, 1, 2):
        raise ValueError("mixt must be 0, 1, or 2")
    if not isinstance(normalize, (bool, np.bool_)) or not isinstance(equalweights, (bool, np.bool_)):
        raise ValueError("normalize and equalweights must be boolean")
    if not isinstance(noise, (bool, np.bool_)) or not isinstance(Ysave, (bool, np.bool_)):
        raise ValueError("noise and Ysave must be boolean")
    refsteps = integer(refsteps, "refsteps")
    newtonsteps = integer(newtonsteps, "newtonsteps", 0)
    reftol = float(reftol)
    if not np.isfinite(reftol) or reftol <= 0:
        raise ValueError("reftol must be finite and positive")

    row_norm = np.linalg.norm(data, axis=1)
    if normalize:
        if np.any(row_norm <= np.finfo(float).tiny):
            raise ValueError("zero rows cannot be normalized to directions")
        data = data / row_norm[:, None]
    elif np.max(np.abs(row_norm - 1)) > 1e-6:
        raise ValueError("rows of Y must be unit vectors; set normalize=True to rescale them")
    elem_size = k * (p + 1)
    if h < elem_size:
        raise ValueError("the retained sample must contain at least k*(p+1) observations")
    total = comb(n, elem_size) if elem_size <= n else 0
    nsamp = min(300, total) if nsamp is None else integer(nsamp, "nsamp", 0)
    if nsamp > total:
        nsamp = 0
    starts, nstarts = subsets(nsamp, n, elem_size, total, random_state=random_state)
    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    component_count = k + int(noise)
    uniform_log_density = float(vMFlogC(0.0, p))
    best = None
    fullsol = np.full(nstarts, np.nan)
    failed = 0
    nonconverged = 0

    for start_index, seed in enumerate(starts):
        directions = np.empty((k, p))
        concentrations = np.empty(k)
        resultants = np.empty(k)
        sizes = np.full(component_count, p + 1.0)
        valid_start = True
        for j in range(k):
            block = data[seed[j * (p + 1):(j + 1) * (p + 1)]]
            resultant = block.sum(axis=0)
            length = np.linalg.norm(resultant)
            directions[j] = resultant / length if length > 1e-12 else block[0]
            resultants[j] = min(length / (p + 1), 1.0)
            concentrations[j] = kappaFS(resultants[j], p, newtonsteps)
        if noise:
            sizes[-1] = p + 1.0
        concentrations = np.asarray(restrKappaFS(
            concentrations, resultants, sizes[:k], p, restrfactor))
        previous_assignment = None
        previous_probabilities = None
        converged = False
        objective = -np.inf
        for _ in range(refsteps):
            log_components = _log_components(data, directions, concentrations,
                                             sizes, h, equalweights, noise,
                                             uniform_log_density)
            labels, retained, trimmed, probabilities, _, _ = _assign(
                log_components, h, mixt, noise)
            if mixt == 0:
                group_labels = labels[retained]
                if noise:
                    sizes[:k] = np.bincount(group_labels[group_labels < k], minlength=k)
                    sizes[-1] = np.count_nonzero(group_labels == k)
                else:
                    sizes[:k] = np.bincount(group_labels, minlength=k)
                update_weights = np.zeros((n, component_count))
                update_weights[retained] = probabilities[retained]
            else:
                sizes = probabilities.sum(axis=0)
                update_weights = probabilities
            if np.any(sizes[:k] <= 0):
                valid_start = False
                break

            next_directions = directions.copy()
            next_concentrations = concentrations.copy()
            next_resultants = resultants.copy()
            for j in range(k):
                resultant = (data * update_weights[:, j, None]).sum(axis=0)
                length = np.linalg.norm(resultant)
                if length <= 1e-12:
                    valid_start = False
                    break
                next_directions[j] = resultant / length
                next_resultants[j] = min(length / sizes[j], 1.0)
                next_concentrations[j] = kappaFS(next_resultants[j], p, newtonsteps)
            if not valid_start:
                break
            next_concentrations = np.asarray(restrKappaFS(
                next_concentrations, next_resultants, sizes[:k], p, restrfactor))
            if np.any(~np.isfinite(next_concentrations)):
                valid_start = False
                break
            assignment_change = (np.mean(labels != previous_assignment)
                                 if previous_assignment is not None else np.inf)
            probability_change = (np.abs(probabilities - previous_probabilities).sum() / n
                                  if previous_probabilities is not None else np.inf)
            directions, concentrations, resultants = (
                next_directions, next_concentrations, next_resultants)
            previous_assignment = labels.copy()
            previous_probabilities = probabilities.copy()
            objective = _objective(log_components, retained, mixt)
            if max(assignment_change, probability_change) <= reftol:
                converged = True
                break

        if not valid_start or not np.isfinite(objective):
            failed += 1
            continue
        if not converged:
            nonconverged += 1
        final_log = _log_components(data, directions, concentrations, sizes,
                                    h, equalweights, noise, uniform_log_density)
        final_labels, final_retained, final_trimmed, final_prob, _, _ = _assign(
            final_log, h, mixt, noise)
        objective = _objective(final_log, final_retained, mixt)
        fullsol[start_index] = objective
        if best is None or objective > best[0]:
            best = (objective, directions.copy(), concentrations.copy(),
                    sizes.copy(), seed.copy(), converged, final_log.copy())

    if best is None:
        raise ValueError("no valid clustering start was found; increase nsamp or reduce k")
    objective, directions, concentrations, sizes, best_seed, converged, final_log = best
    labels, retained, trimmed, probabilities, maximum, mixture_log = _assign(
        final_log, h, mixt, noise)
    assignments = labels.astype(int)
    assignments[trimmed] = -1
    if noise:
        assignments[assignments == k] = k
    classification_log_likelihood = float(maximum[retained].sum())
    neg2loglik = -2 * classification_log_likelihood
    n_parameters = k * (p - 1) + k + (component_count - 1 if not equalweights else 0)
    result = Result(
        idx=assignments, muopt=directions, kappaopt=concentrations[:k],
        postprob=probabilities, h=h, obj=float(objective), NlogL=float(neg2loglik),
        bs=best_seed, fullsol=fullsol, notconver=nonconverged / max(nstarts, 1),
        equalweights=bool(equalweights), mixt=mixt, noise=bool(noise),
        sizes=np.bincount(assignments[assignments >= 0], minlength=component_count),
        CLACLA=float(neg2loglik + n_parameters * np.log(h)) if mixt == 0 else None,
        MIXMIX=float(-2 * logsumexp(mixture_log[retained]) + n_parameters * np.log(h)) if mixt > 0 else None,
        MIXCLA=float(neg2loglik + n_parameters * np.log(h)) if mixt > 0 else None,
        noiseprop=float(sizes[-1] / h) if noise else None,
        converged=bool(converged), failed_starts=failed,
    )
    if Ysave:
        result.Y = data.copy()
    return result
