"""Generate covariance matrices for Gaussian parsimonious clustering models."""
import numpy as np

from ._common import integer
from .restreigen import restreigen


_MODELS = {
    "VVE": ("variable", "variable", "equal"),
    "EVE": ("equal", "variable", "equal"),
    "VVV": ("variable", "variable", "variable"),
    "EVV": ("equal", "variable", "variable"),
    "VEE": ("variable", "equal", "equal"),
    "EEE": ("equal", "equal", "equal"),
    "VEV": ("variable", "equal", "variable"),
    "EEV": ("equal", "equal", "variable"),
    "VVI": ("variable", "variable", "identity"),
    "EVI": ("equal", "variable", "identity"),
    "VEI": ("variable", "equal", "identity"),
    "EEI": ("equal", "equal", "identity"),
    "VII": ("variable", "spherical", "identity"),
    "EII": ("equal", "spherical", "identity"),
}


def genSigmaGPCM(v, k, pa, *, random_state=None):
    """Generate a ``v x v x k`` array of GPCM covariance matrices.

    ``pa`` must be a mapping containing ``pars`` with one of the 14 model
    codes. Volumes vary or are shared, shape spectra vary or are shared, and
    orientations vary, are shared, or are axis aligned according to the code.
    Pass ``random_state`` for reproducible generation. Set
    ``exactrestriction=True`` and provide ``cdet``, ``shw``, and ``shb`` to
    generate spectra satisfying the requested determinant and shape ratios.
    """
    v = integer(v, "v")
    k = integer(k, "k")
    if not isinstance(pa, dict) or "pars" not in pa:
        raise ValueError("pa must be a mapping with a 'pars' GPCM model code")
    model = str(pa["pars"]).upper()
    if model not in _MODELS:
        raise ValueError(f"Unknown GPCM model {model!r}; expected one of {', '.join(_MODELS)}")
    exact = pa.get("exactrestriction", False)
    if not isinstance(exact, (bool, np.bool_)):
        raise ValueError("exactrestriction must be boolean")

    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    volumes = rng.random(k)
    # Avoid a numerically singular component volume.
    while np.any(volumes == 0):
        volumes[volumes == 0] = rng.random(np.count_nonzero(volumes == 0))
    if exact:
        try:
            cdet = float(pa["cdet"])
            shw = float(pa["shw"])
            shb = float(pa["shb"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("exactrestriction requires numeric cdet, shw, and shb values") from exc
        if not np.isfinite(cdet) or cdet < 1:
            raise ValueError("cdet must be finite and at least 1")
        if not np.isfinite(shw) or not np.isfinite(shb) or shw < 1 or shb < 1 or shb > shw:
            raise ValueError("shw and shb must be finite, at least 1, with shb <= shw")
        target_det_ratio = cdet ** (1 / v)
        for _ in range(100_000):
            if volumes.max() / volumes.min() >= target_det_ratio:
                break
            left, right = rng.gamma(.5, 1, size=k), rng.gamma(.5, 1, size=k)
            volumes = left / (left + right)
        else:
            raise ValueError("cdet is too large for the requested number of components")
        volumes = restreigen(volumes[None, :], np.ones(k), target_det_ratio).reshape(-1)

    shapes = np.empty((k, v))
    if exact:
        shapes = _exact_shapes(v, k, shw, shb, rng).T
    orientations = np.empty((k, v, v))
    rho = rng.uniform(-1.0, 1.0)
    toeplitz = rho ** np.abs(np.subtract.outer(np.arange(v), np.arange(v)))
    chol = np.linalg.cholesky(toeplitz)
    for j in range(k):
        if not exact:
            spectrum = np.sort(rng.random(v))
            if np.any(spectrum == 0):
                spectrum[spectrum == 0] = np.nextafter(0.0, 1.0)
            shapes[j] = spectrum / np.exp(np.mean(np.log(spectrum)))
        sample = rng.standard_normal((10, v)) @ chol
        sample_cov = np.atleast_2d(np.cov(sample, rowvar=False, ddof=1))
        _, vectors = np.linalg.eigh(sample_cov)
        orientations[j] = vectors

    volume_mode, shape_mode, orientation_mode = _MODELS[model]
    result = np.empty((v, v, k))
    for j in range(k):
        volume = volumes[j] if volume_mode == "variable" else volumes[0]
        if shape_mode == "spherical":
            shape = np.ones(v)
        else:
            shape = shapes[j] if shape_mode == "variable" else shapes[0]
        if orientation_mode == "identity":
            orientation = np.eye(v)
        else:
            orientation = orientations[j] if orientation_mode == "variable" else orientations[0]
        result[:, :, j] = volume * (orientation * shape) @ orientation.T
        result[:, :, j] = (result[:, :, j] + result[:, :, j].T) / 2
    return result


def _exact_shapes(v, k, shw, shb, rng):
    """Construct shape spectra under within/across-component ratio limits."""
    if v == 1:
        return np.ones((v, k))
    if k == 1:
        values = np.sort(rng.random(v))
        values[values == 0] = np.nextafter(0.0, 1.0)
        if values[-1] / values[0] < shw:
            for _ in range(100_000):
                values = rng.random(v)
                values[values == 0] = np.nextafter(0.0, 1.0)
                if values.max() / values.min() >= shw:
                    break
            else:
                raise ValueError("Unable to generate the requested within-component shape ratio")
        values.sort()
        return (values / np.exp(np.mean(np.log(values))))[:, None]

    for _ in range(50_000):
        gamma = np.empty((v, k))
        for j in range(k):
            candidate = rng.random(v)
            candidate[candidate == 0] = np.nextafter(0.0, 1.0)
            candidate /= np.exp(np.mean(np.log(candidate)))
            if j == 0:
                for _ in range(100_000):
                    if candidate.max() / candidate.min() >= shw:
                        break
                    candidate = rng.random(v)
                    candidate[candidate == 0] = np.nextafter(0.0, 1.0)
                    candidate /= np.exp(np.mean(np.log(candidate)))
                else:
                    raise ValueError("shw is too large to generate a shape spectrum")
                candidate.sort()
            elif j == 1:
                for _ in range(100_000):
                    if np.max(candidate / gamma[:, 0]) >= shb:
                        break
                    left, right = rng.gamma(.5, 1, size=(2, v))
                    candidate = left / (left + right)
                    candidate.sort()
                    candidate /= np.exp(np.mean(np.log(candidate)))
                else:
                    raise ValueError("shb is too large relative to shw")
            gamma[:, j] = candidate

        constrained = gamma.copy()
        difference = np.inf
        within_error = 0.0
        for _ in range(5):
            work = constrained.copy()
            if within_error < 0:
                work[-1, :] *= 1 + rng.random()
            ratios = work.max(axis=0) / work.min(axis=0)
            for j in np.flatnonzero(ratios > shw):
                work[:, j] = restreigen(work[:, j, None], np.ones(1), shw).ravel()
            geometric = np.exp(np.mean(np.log(work), axis=0))
            work /= geometric
            if k > 1:
                weights = 100 * rng.random(k)
                row_ratios = work.max(axis=1) / work.min(axis=1)
                for i in np.flatnonzero(row_ratios > shb):
                    work[i, :] = restreigen(work[i, :][None, :], weights, shb).ravel()
                geometric = np.exp(np.mean(np.log(work), axis=0))
                work /= geometric
                across_error = float(np.max(work.max(axis=1) / work.min(axis=1)) - shb)
            else:
                across_error = 0.0
            within_error = float(np.max(work.max(axis=0) / work.min(axis=0)) - shw)
            difference = max(abs(across_error), abs(within_error))
            constrained = work
            if difference < .01:
                return constrained
    raise ValueError("Could not generate shape spectra satisfying shw and shb")
