"""Compute principal components and observation distances."""
import numpy as np
from ._common import Result, integer
from .mcd import mcd
from .FSM import FSM
from .MMmult import MMmult


def pcaFS(Y, *, standardize=True, NumComponents=None, robust=True,
          nsamp=500, random_state=None):
    """Run PCA and return loadings, scores, variance summaries, and distances.

    Rows containing a missing or infinite value are excluded from fitting and
    receive NaN scores and distances. Robust fitting uses the forward search
    by default; ``robust`` may also be ``False`` or a dictionary with
    ``class`` (``"FS"``, ``"MCD"``, or ``"MM"``), ``bsb`` (zero-based row
    indices or a logical mask), ``conflev``, ``bdp``, and ``eff``.
    The local FS detector uses the package's experimental first-envelope
    crossing rule. Graphical outputs and table formatting are not included.
    """
    values = np.asarray(Y, dtype=float)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 1:
        raise ValueError("Y must be a matrix with at least two rows and one column")
    if not isinstance(standardize, (bool, np.bool_)):
        raise ValueError("standardize must be True or False")
    if isinstance(robust, dict):
        robust_options = robust
        unknown = set(robust_options) - {"class", "bsb", "conflev", "bdp", "eff"}
        if unknown:
            raise ValueError(f"unknown robust option(s): {', '.join(sorted(unknown))}")
    elif isinstance(robust, (bool, np.bool_)):
        robust_options = {"class": "FS"} if robust else None
    else:
        raise ValueError("robust must be a boolean or a dictionary of robust options")
    valid = np.isfinite(values).all(axis=1)
    clean = values[valid]
    n, p = clean.shape
    if n < 2:
        raise ValueError("At least two complete observations are required")
    selected = np.arange(n)
    outliers = np.array([], dtype=int)
    robust_class = None
    if robust_options is not None:
        robust_class = str(robust_options.get("class", "FS")).upper()
        conflev = float(robust_options.get("conflev", 0.99))
        if not 0 < conflev < 1:
            raise ValueError("robust.conflev must be between zero and one")
        if "bsb" in robust_options:
            subset = np.asarray(robust_options["bsb"])
            if subset.dtype == bool:
                if subset.ndim != 1 or subset.size not in (n, values.shape[0]):
                    raise ValueError("robust.bsb logical mask must have one entry per input or complete row")
                selected = np.flatnonzero(subset[valid]) if subset.size == values.shape[0] else np.flatnonzero(subset)
            else:
                if subset.ndim != 1 or not np.isfinite(subset.astype(float)).all():
                    raise ValueError("robust.bsb must be a vector of row indices or a logical mask")
                if np.any(subset != np.floor(subset)):
                    raise ValueError("robust.bsb indices must be integers")
                input_indices = np.unique(subset.astype(int))
                valid_indices = np.flatnonzero(valid)
                if np.any((input_indices < 0) | (input_indices >= values.shape[0])):
                    raise ValueError("robust.bsb contains an out-of-range row index")
                selected = np.searchsorted(valid_indices, input_indices)
                if np.any(selected >= n) or np.any(valid_indices[selected] != input_indices):
                    raise ValueError("robust.bsb includes a missing row")
            outliers = np.setdiff1d(np.arange(n), selected)
        elif robust_class == "MCD":
            fit = mcd(clean, bdp=robust_options.get("bdp", 0.5),
                      conflev=conflev, nsamp=nsamp, random_state=random_state)
            outliers = np.asarray(fit.reweighted.outliers, dtype=int)
            selected = np.setdiff1d(np.arange(n), outliers)
        elif robust_class == "MM":
            fit = MMmult(clean, bdp=robust_options.get("bdp", 0.5),
                         eff=robust_options.get("eff", 0.95), conflev=conflev,
                         nsamp=nsamp, random_state=random_state)
            outliers = np.asarray(fit.outliers, dtype=int)
            selected = np.setdiff1d(np.arange(n), outliers)
        elif robust_class == "FS":
            # The local FSM port uses an experimental first-envelope crossing
            # detector; the selected subset still provides a robust PCA basis.
            fit = FSM(clean, nsamp=nsamp, random_state=random_state,
                      signal_prob=conflev, conflev=conflev)
            outliers = np.asarray(fit.outliers, dtype=int)
            selected = np.setdiff1d(np.arange(n), outliers)
        else:
            raise ValueError("robust.class must be 'FS', 'MCD', or 'MM'")
        if selected.size < 2:
            raise ValueError("robust PCA needs at least two selected observations")
    basis = clean[selected]
    center = basis.mean(axis=0)
    scales = basis.std(axis=0, ddof=1) if standardize else np.ones(p)
    if np.any(scales <= 0) or not np.all(np.isfinite(scales)):
        raise ValueError("PCA cannot use constant or invalid columns")
    z = (clean - center) / scales
    z_basis = (basis - center) / scales
    covariance = z_basis.T @ z_basis / (selected.size - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    eigenvectors = eigenvectors[:, order]
    max_components = min(selected.size - 1, p)
    eigenvalues[max_components:] = 0.0
    if NumComponents is None:
        total_variance = float(eigenvalues.sum())
        cumulative = np.cumsum(eigenvalues) / total_variance if total_variance else np.zeros(p)
        count = int(np.searchsorted(cumulative, 0.95 ** p, side="left") + 1)
        count = min(max(count, 1), max_components)
        if count == 1 and p > 1 and max_components > 1:
            count = 2
    else:
        count = integer(NumComponents, "NumComponents")
        if count > max_components:
            raise ValueError(f"NumComponents must not exceed {max_components}")
    for j in range(count):
        pivot = int(np.argmax(np.abs(eigenvectors[:, j])))
        if eigenvectors[pivot, j] < 0:
            eigenvectors[:, j] *= -1
    coeff = eigenvectors[:, :count]
    latent = eigenvalues[:p]
    total = float(latent.sum())
    percent = 100 * latent / total if total > 0 else np.zeros(p)
    explained = np.column_stack((latent, percent, np.cumsum(percent)))
    score = np.full((values.shape[0], count), np.nan)
    variable_scales = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    loadings = coeff * np.sqrt(latent[:count])[None, :] / variable_scales[:, None]
    communalities = np.column_stack((loadings**2, np.cumsum(loadings**2, axis=1)[:, 1:]))
    clean_scores = ((clean - center) / scales) @ coeff
    score[valid] = clean_scores
    orthogonal = np.full(values.shape[0], np.nan)
    score_distance = np.full(values.shape[0], np.nan)
    reconstruction = clean_scores @ coeff.T
    orthogonal[valid] = np.linalg.norm(z - reconstruction, axis=1)
    positive = latent[:count] > np.finfo(float).eps * max(latent[0], 1.0)
    if np.any(positive):
        score_distance[valid] = np.sqrt(np.sum(clean_scores[:, positive]**2 / latent[None, :count][:, positive], axis=1))
    else:
        score_distance[valid] = 0.0
    original_outliers = np.flatnonzero(valid)[outliers] if outliers.size else outliers
    return Result(class_name="pcaFS", Rtable=covariance, explained=explained,
                  coeff=coeff, loadings=loadings, score=score,
                  communalities=communalities, orthDist=orthogonal,
                  scoreDist=score_distance, mu=center, sigma=scales,
                  valid_rows=valid, subset=np.flatnonzero(valid)[selected],
                  outliers=original_outliers, robust_class=robust_class,
                  robust_fit=fit if robust_options is not None and "bsb" not in robust_options else None)
