"""Generate coordinates for a two-dimensional covariance ellipse."""
import numpy as np
from scipy.stats import chi2


def ellipse(mu, Sigma, conflev=None, *, npoints=630):
    """Return contour coordinates for a bivariate covariance ellipse.

    ``conflev`` below one is interpreted as a probability level. Values at
    least one are used directly as the squared Mahalanobis radius. The default
    contour encloses 95 percent under a bivariate normal model.
    """
    center = np.asarray(mu, dtype=float).reshape(-1)
    covariance = np.asarray(Sigma, dtype=float)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError("mu must contain two finite coordinates")
    if covariance.shape != (2, 2) or not np.isfinite(covariance).all():
        raise ValueError("Sigma must be a finite 2 by 2 matrix")
    if not np.allclose(covariance, covariance.T, rtol=1e-12, atol=1e-14):
        raise ValueError("Sigma must be symmetric")
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if np.any(eigenvalues <= 0):
        raise ValueError("Sigma must be positive definite")
    if conflev is None:
        radius2 = float(chi2.ppf(0.95, 2))
    else:
        conflev = float(conflev)
        if not np.isfinite(conflev) or conflev <= 0:
            raise ValueError("conflev must be finite and positive")
        radius2 = float(chi2.ppf(conflev, 2)) if conflev < 1 else conflev
    if isinstance(npoints, (bool, np.bool_)) or not np.isscalar(npoints) or int(npoints) != npoints or npoints < 4:
        raise ValueError("npoints must be an integer of at least 4")
    angles = np.linspace(0.0, 2.0 * np.pi, int(npoints))
    unit_circle = np.vstack((np.cos(angles), np.sin(angles)))
    transform = eigenvectors @ np.diag(np.sqrt(eigenvalues * radius2))
    return (center[:, None] + transform @ unit_circle).T
