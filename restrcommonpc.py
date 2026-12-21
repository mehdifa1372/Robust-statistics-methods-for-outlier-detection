"""Impose common principal directions on a collection of scatter matrices."""
import numpy as np
from scipy.linalg import null_space

from ._common import Result, integer


def _margins(direction, scatters):
    """Return each group's variance advantage along direction over its complement."""
    basis = null_space(np.asarray(direction, dtype=float).reshape(1, -1))
    out = np.empty(scatters.shape[2], dtype=float)
    for j in range(scatters.shape[2]):
        scatter = scatters[:, :, j]
        along = float(direction @ scatter @ direction)
        residual = basis.T @ scatter @ basis
        out[j] = along - float(np.linalg.eigvalsh((residual + residual.T) / 2)[-1])
    return out


def _major_axis_2d(scatters, weights, ngrid):
    k = scatters.shape[2]
    angles = np.arange(ngrid) * (np.pi / ngrid)
    margins = np.empty((ngrid, k))
    pooled_variance = np.empty(ngrid)
    for i, angle in enumerate(angles):
        u = np.array([np.cos(angle), np.sin(angle)])
        v = np.array([-np.sin(angle), np.cos(angle)])
        for j in range(k):
            margins[i, j] = u @ scatters[:, :, j] @ u - v @ scatters[:, :, j] @ v
        pooled_variance[i] = sum(weights[j] * (u @ scatters[:, :, j] @ u)
                                 for j in range(k))
    feasible = np.all(margins >= 0, axis=1)
    if np.any(feasible):
        candidates = np.flatnonzero(feasible)
        index = candidates[np.argmax(pooled_variance[candidates])]
        found = True
    else:
        index = int(np.argmax(np.min(margins, axis=1)))
        found = False
    angle = angles[index]
    return np.array([np.cos(angle), np.sin(angle)]), margins[index], found


def _major_axis_nd(scatters, weights, niter, rng):
    """Use seeded candidates and shrinking random-tangent steps on the sphere."""
    v, _, k = scatters.shape
    pooled = np.einsum("k,ijk->ij", weights, scatters)
    candidates = []
    for j in range(k):
        _, vectors = np.linalg.eigh(scatters[:, :, j])
        candidates.append(vectors[:, -1])
    _, vectors = np.linalg.eigh(pooled)
    candidates.append(vectors[:, -1])
    values = [_margins(u / np.linalg.norm(u), scatters).min() for u in candidates]
    direction = np.asarray(candidates[int(np.argmax(values))], dtype=float)
    direction /= np.linalg.norm(direction)
    best = float(max(values))
    step = 0.2
    for _ in range(niter):
        improved = False
        for _ in range(2 * v):
            tangent = rng.normal(size=v)
            tangent -= tangent.dot(direction) * direction
            norm = np.linalg.norm(tangent)
            if norm <= np.finfo(float).eps:
                continue
            proposal = direction + step * tangent / norm
            proposal /= np.linalg.norm(proposal)
            score = float(_margins(proposal, scatters).min())
            if score > best + 1e-10:
                direction, best, improved = proposal, score, True
        if not improved:
            step /= 2
            if step < 1e-6:
                break
    margins = _margins(direction, scatters)
    return direction, margins, bool(np.all(margins >= -1e-8))


def restrcommonpc(Sigmaini, niini, ncomp=1, *, majoraxis=False, ngrid=4000,
                  niter=200, random_state=None):
    """Return eigensystems whose first principal directions are shared.

    Parameters
    ----------
    Sigmaini : array_like, shape (p, p, k)
        Symmetric scatter matrix for each group.
    niini : array_like, shape (k,)
        Nonnegative group weights, typically retained group sizes.
    ncomp : int, default=1
        Number of leading shared directions. Values are limited to ``p - 1``
        so the remaining group-specific subspace is nonempty.
    majoraxis : bool, default=False
        If true, require the shared direction to be dominant in every group.
        If no such direction is found, return the best worst-case compromise
        and set ``info.feasible`` to false.
    ngrid : int, default=4000
        Angular grid size for the exact 2D major-axis search.
    niter : int, default=200
        Refinement rounds for the higher-dimensional major-axis search.
    random_state : int or numpy.random.Generator, optional
        Random source for the higher-dimensional heuristic.

    Returns
    -------
    Result
        ``U`` contains orthogonal eigenvectors by group, ``Lambda_vk`` contains
        the corresponding variances, and ``info`` reports major-axis margins
        and feasibility.
    """
    scatters = np.asarray(Sigmaini, dtype=float)
    if scatters.ndim == 2:
        scatters = scatters[:, :, None]
    if scatters.ndim != 3 or scatters.shape[0] != scatters.shape[1]:
        raise ValueError("Sigmaini must have shape (p, p, k)")
    p, _, k = scatters.shape
    if p < 2 or k < 1 or not np.isfinite(scatters).all():
        raise ValueError("scatter matrices must be finite and have p >= 2")
    if not np.allclose(scatters, scatters.swapaxes(0, 1), rtol=1e-10, atol=1e-12):
        raise ValueError("each scatter matrix must be symmetric")
    scatters = (scatters + scatters.swapaxes(0, 1)) / 2
    sizes = np.asarray(niini, dtype=float).reshape(-1)
    if sizes.shape != (k,) or np.any(~np.isfinite(sizes)) or np.any(sizes < 0) or sizes.sum() <= 0:
        raise ValueError("niini must contain k nonnegative weights with a positive sum")
    ncomp = integer(ncomp, "ncomp")
    if not 1 <= ncomp <= p - 1:
        raise ValueError("ncomp must lie between 1 and p-1")
    if not isinstance(majoraxis, (bool, np.bool_)):
        raise ValueError("majoraxis must be boolean")
    ngrid = integer(ngrid, "ngrid")
    niter = integer(niter, "niter")
    if majoraxis and ncomp != 1:
        raise ValueError("majoraxis=True requires ncomp=1")
    weights = sizes / sizes.sum()
    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)

    pooled = np.einsum("k,ijk->ij", weights, scatters)
    if majoraxis:
        if p == 2:
            common, margins, feasible = _major_axis_2d(scatters, weights, ngrid)
        else:
            common, margins, feasible = _major_axis_nd(scatters, weights, niter, rng)
    else:
        _, vectors = np.linalg.eigh(pooled)
        common = vectors[:, ::-1][:, :ncomp]
        complement = vectors[:, ::-1][:, ncomp:]
        feasible = True
        margins = _margins(common[:, 0], scatters) if ncomp == 1 else np.array([], dtype=float)
        if ncomp == 1:
            feasible = bool(np.all(margins >= -1e-8))

    if majoraxis:
        complement = null_space(common.reshape(1, -1))
    U = np.empty((p, p, k), dtype=float)
    eigenvalues = np.empty((p, k), dtype=float)
    for j in range(k):
        shared_values = np.diag(common.T @ scatters[:, :, j] @ common)
        if complement.shape[1]:
            reduced = complement.T @ scatters[:, :, j] @ complement
            values, vectors = np.linalg.eigh((reduced + reduced.T) / 2)
            order = np.argsort(values)[::-1]
            residual_values = values[order]
            residual_vectors = complement @ vectors[:, order]
        else:
            residual_values = np.empty(0)
            residual_vectors = np.empty((p, 0))
        U[:, :, j] = np.column_stack((common, residual_vectors))
        eigenvalues[:, j] = np.r_[shared_values, residual_values]

    info = Result(feasible=bool(feasible), margin=np.asarray(margins),
                  u=common[:, 0].copy() if ncomp == 1 else np.array([]))
    return Result(U=U, Lambda_vk=eigenvalues, info=info)
