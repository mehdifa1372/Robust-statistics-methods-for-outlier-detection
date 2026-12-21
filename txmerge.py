"""Merge inflated trimmed-clustering components into target groups."""
import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import pdist, squareform

from ._common import Result, integer
from .overlap import overlap
from .tclust import tclust
from .tkmeans import tkmeans


def txmerge(Y, k, g, *, tkm=True, dist=0, alpha=0.0, linkagearg="single",
            tx_opt=None, tx_out=False, ysave=False, random_state=None):
    """Fit ``k`` components and merge them into groups or by DEMP threshold.

    ``tkm=True`` uses trimmed k-means and ``False`` uses tclust. Integer ``g``
    specifies the retained group count. A fractional ``g`` in (0, 1) specifies
    a minimum pairwise overlap and is supported only with ``dist=1`` (DEMP).
    Missing rows and trimmed rows receive label -1. ``tx_opt`` passes options
    to the selected clustering estimator. Graphical options are omitted.
    """
    values = np.asarray(Y, dtype=float)
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("Y must be a two-dimensional data matrix")
    valid = np.isfinite(values).all(axis=1)
    units = np.flatnonzero(valid)
    data = values[valid]
    k = integer(k, "k", 2)
    if isinstance(g, (bool, np.bool_)) or not np.isscalar(g) or not np.isfinite(g):
        raise ValueError("g must be a finite scalar")
    g = float(g)
    if not isinstance(tkm, (bool, np.bool_)):
        raise ValueError("tkm must be boolean")
    options = {} if tx_opt is None else dict(tx_opt)
    if tkm:
        allowed = {"nsamp", "max_iter", "tol"}
        unknown = set(options) - allowed
        if unknown:
            raise ValueError(f"Unsupported tkmeans options: {sorted(unknown)}")
        fit = tkmeans(data, k, alpha, random_state=random_state, **options)
    else:
        allowed = {"restrfactor", "nsamp", "mixt", "equalweights", "max_iter", "tol"}
        unknown = set(options) - allowed
        if unknown:
            raise ValueError(f"Unsupported tclust options: {sorted(unknown)}")
        fit = tclust(data, k, alpha, random_state=random_state, **options)

    proportions = fit.sizes / fit.sizes.sum()
    overlap_map, *_ = overlap(k, data.shape[1], proportions, fit.muopt, fit.sigmaopt)
    pairwise = overlap_map + overlap_map.T
    np.fill_diagonal(pairwise, 0.0)
    if isinstance(dist, str):
        distance_name = dist.lower()
        use_demp = False
    elif np.isscalar(dist) and dist in (0, 1):
        use_demp = bool(dist)
        distance_name = "euclidean"
    else:
        raise ValueError("dist must be 0, 1, or a scipy-compatible distance name")

    if 0 < g < 1:
        if not use_demp:
            raise ValueError("A fractional g threshold requires dist=1 (DEMP)")
        parent = np.arange(k)

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return int(i)

        for i in range(k - 1):
            for j in range(i + 1, k):
                if pairwise[i, j] >= g:
                    ri, rj = root(i), root(j)
                    if ri != rj:
                        parent[rj] = ri
        roots = np.array([root(i) for i in range(k)])
        ordered_roots = sorted(np.unique(roots), key=lambda item: int(np.flatnonzero(roots == item)[0]))
        component_labels = np.array([ordered_roots.index(item) for item in roots])
    elif g.is_integer() and 1 <= int(g) <= k:
        groups = int(g)
        if groups == k:
            component_labels = np.arange(k)
        elif groups == 1:
            component_labels = np.zeros(k, dtype=int)
        else:
            if use_demp:
                distances = np.maximum(2.0 - pairwise, 0.0)
            else:
                distances = squareform(pdist(fit.muopt, metric=distance_name))
            tree = linkage(squareform(distances, checks=False), method=linkagearg)
            component_labels = cut_tree(tree, n_clusters=[groups]).reshape(-1)
    else:
        raise ValueError("g must be an integer from 1 to k or an overlap threshold in (0, 1)")

    labels = np.full(values.shape[0], -1, dtype=int)
    local_labels = np.asarray(fit.idx, dtype=int)
    retained = local_labels >= 0
    labels[units[retained]] = component_labels[local_labels[retained]]
    result = Result(method="txmerge", PairOver=np.triu(pairwise, k=1), mergID=labels,
                    component_labels=component_labels, units=units, g=g,
                    distance="DEMP" if use_demp else distance_name,
                    linkagearg=linkagearg, tkm=bool(tkm))
    if tx_out:
        result.txOut = fit
    if ysave:
        result.Y = values.copy()
    return result
