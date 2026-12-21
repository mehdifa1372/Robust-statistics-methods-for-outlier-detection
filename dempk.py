"""Merge trimmed k-means components using pairwise overlap probabilities."""
import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform

from ._common import Result, integer
from .overlap import overlap
from .tkmeans import tkmeans


def dempk(Y, k, g, *, alpha=0.0, linkagearg="single", tkmeans_opt=None,
          tkmeans_out=False, ysave=False, random_state=None):
    """Merge components from trimmed k-means by target count or overlap cutoff.

    If ``g`` is an integer, hierarchical merging stops at that many groups.
    If ``0 < g < 1``, components linked by pairwise overlap at least ``g``
    are merged. Labels use zero-based component indices; trimmed or incomplete
    input rows receive label ``-1``. The result contains overlap and labels.
    """
    values = np.asarray(Y, dtype=float)
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("Y must be a two-dimensional data matrix")
    valid = np.isfinite(values).all(axis=1)
    units = np.flatnonzero(valid)
    data = values[valid]
    k = integer(k, "k")
    try:
        if isinstance(g, (bool, np.bool_)) or not np.isscalar(g):
            raise ValueError
        g = float(g)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("g must be a finite scalar") from None
    if not np.isfinite(g):
        raise ValueError("g must be a finite scalar")
    if isinstance(linkagearg, str):
        method = linkagearg.lower()
    else:
        raise ValueError("linkagearg must be a linkage method name")
    methods = {"single", "complete", "average", "weighted", "centroid", "median", "ward"}
    if method not in methods:
        raise ValueError(f"linkagearg must be one of {sorted(methods)}")
    options = {} if tkmeans_opt is None else dict(tkmeans_opt)
    allowed = {"nsamp", "max_iter", "tol"}
    unknown = set(options) - allowed
    if unknown:
        raise ValueError(f"Unsupported tkmeans options: {sorted(unknown)}")
    fit = tkmeans(data, k, alpha, random_state=random_state, **options)
    if k < 2:
        raise ValueError("k must be at least 2 for component merging")

    proportions = fit.sizes / fit.sizes.sum()
    overlap_map, *_ = overlap(k, data.shape[1], proportions, fit.muopt, fit.sigmaopt)
    pairwise = overlap_map + overlap_map.T
    np.fill_diagonal(pairwise, 0.0)

    if 0 < g < 1:
        parent = np.arange(k)

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return int(i)

        for i in range(k - 1):
            for j in range(i + 1, k):
                if pairwise[i, j] >= g:
                    left, right = root(i), root(j)
                    if left != right:
                        parent[right] = left
        roots = np.array([root(i) for i in range(k)])
        root_order = sorted(np.unique(roots), key=lambda r: int(np.flatnonzero(roots == r)[0]))
        component_labels = np.array([root_order.index(r) for r in roots], dtype=int)
    elif g.is_integer() and 1 <= int(g) <= k:
        groups = int(g)
        if groups == k:
            component_labels = np.arange(k)
        elif groups == 1:
            component_labels = np.zeros(k, dtype=int)
        else:
            distances = np.maximum(2.0 - pairwise, 0.0)
            tree = linkage(squareform(distances, checks=False), method=method)
            component_labels = cut_tree(tree, n_clusters=[groups]).reshape(-1)
    else:
        raise ValueError("g must be an integer group count in [1, k] or an overlap cutoff in (0, 1)")

    labels = np.full(values.shape[0], -1, dtype=int)
    labels[units] = np.where(fit.idx >= 0, component_labels[np.maximum(fit.idx, 0)], -1)
    upper_pairwise = np.triu(pairwise, k=1)
    result = Result(method="dempk", PairOver=upper_pairwise,
                    mergID=labels, component_labels=component_labels,
                    units=units, linkagearg=method, g=g)
    if tkmeans_out:
        result.tkmeansOut = fit
    if ysave:
        result.Y = values.copy()
    return result
