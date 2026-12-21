"""Estimate variance-inflation outlier-model weights for linear regression."""

import numpy as np
from scipy.optimize import minimize

from ._common import Result


def VIOM(y, X, dw, *, intercept=True, mult=False, trim=None, trsh=0.0,
         cook=False, max_iter=1000, tol=1e-9):
    """Estimate downweighting weights under a variance-inflation model.

    ``dw`` identifies candidate variance-inflation outliers and ``trim``
    identifies rows forced to weight zero. All row indices are zero-based.
    With ``mult=False`` (default), each candidate's weight is estimated
    independently by the closed-form REML formula of Thompson (1985), or
    Cook et al.'s MLE formula when ``cook=True``. With ``mult=True``, the
    candidate variance components are estimated jointly by restricted
    maximum likelihood. The result contains observation weights ``w`` and
    weighted least-squares coefficients ``beta``.

    ``trsh >= 1`` excludes candidate rows whose preliminary residual exceeds
    the threshold. For ``0 < trsh < 1``, estimated weights below the
    threshold are set to zero.
    """
    response = np.asarray(y, dtype=float).reshape(-1)
    design = np.asarray(X, dtype=float)
    if design.ndim == 1:
        design = design[:, None]
    if design.ndim != 2 or design.shape[0] != response.size or design.shape[1] == 0:
        raise ValueError("X must be a nonempty matrix with one row per response")
    if not isinstance(intercept, (bool, np.bool_)):
        raise ValueError("intercept must be boolean")
    if intercept:
        design = np.column_stack((np.ones(response.size), design))
    if not np.isfinite(response).all() or not np.isfinite(design).all():
        raise ValueError("y and X must contain finite values")
    n, p = design.shape
    if n <= p or np.linalg.matrix_rank(design) < p:
        raise ValueError("X must have full column rank and more rows than columns")

    def indices(values, name):
        if values is None:
            return np.empty(0, dtype=int)
        raw = np.asarray(values)
        if raw.size == 0:
            return np.empty(0, dtype=int)
        raw = raw.reshape(-1)
        try:
            numeric = raw.astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain zero-based integer row indices") from exc
        if (not np.isfinite(numeric).all() or np.any(numeric != np.floor(numeric))
                or np.any(numeric < 0) or np.any(numeric >= n)):
            raise ValueError(f"{name} contains invalid row indices")
        result = numeric.astype(int)
        if np.unique(result).size != result.size:
            raise ValueError(f"{name} indices must be unique")
        return result

    candidates = indices(dw, "dw")
    trimmed = indices(trim, "trim")
    if np.intersect1d(candidates, trimmed).size:
        raise ValueError("dw and trim must be disjoint")
    trsh = float(trsh)
    if not np.isfinite(trsh) or trsh < 0:
        raise ValueError("trsh must be finite and nonnegative")
    if not isinstance(mult, (bool, np.bool_)) or not isinstance(cook, (bool, np.bool_)):
        raise ValueError("mult and cook must be boolean")
    if (not np.isscalar(max_iter) or not np.isfinite(max_iter)
            or int(max_iter) != max_iter or max_iter < 1
            or not np.isfinite(tol) or tol <= 0):
        raise ValueError("max_iter and tol must be positive")

    weights = np.ones(n)
    weights[trimmed] = 0.0
    clean = np.setdiff1d(np.arange(n), np.r_[candidates, trimmed])
    excluded = np.empty(0, dtype=int)
    if trsh >= 1 and candidates.size:
        if clean.size < p or np.linalg.matrix_rank(design[clean]) < p:
            raise ValueError("Rows outside dw and trim do not identify a full-rank preliminary model")
        preliminary = np.linalg.lstsq(design[clean], response[clean], rcond=None)[0]
        excluded = candidates[np.abs(response[candidates] - design[candidates] @ preliminary) > trsh]
        weights[excluded] = 0.0
    active_candidates = np.setdiff1d(candidates, excluded)
    retained = np.setdiff1d(np.arange(n), np.r_[trimmed, excluded])
    if retained.size < p or np.linalg.matrix_rank(design[retained]) < p:
        raise ValueError("The retained observations do not identify a full-rank model")

    if active_candidates.size and mult:
        # Restricted likelihood for V = sigma^2(I + Z diag(q) Z'), with
        # q_i = tau_i^2 / sigma^2. The Woodbury form keeps the optimization
        # small because the random effects occur only at the candidate rows.
        x, response_fit = design[retained], response[retained]
        positions = np.searchsorted(retained, active_candidates)
        if np.any(positions >= retained.size) or not np.array_equal(retained[positions], active_candidates):
            raise RuntimeError("Internal row-index mapping failed")

        def reml_objective(log_q):
            q = np.exp(np.clip(log_q, -30, 30))
            v = np.eye(retained.size)
            v[positions, positions] += q
            sign_v, logdet_v = np.linalg.slogdet(v)
            if sign_v <= 0:
                return np.inf
            vinv_x = np.linalg.solve(v, x)
            vinv_y = np.linalg.solve(v, response_fit)
            information = x.T @ vinv_x
            sign_i, logdet_i = np.linalg.slogdet(information)
            if sign_i <= 0:
                return np.inf
            beta = np.linalg.solve(information, x.T @ vinv_y)
            residual = response_fit - x @ beta
            quadratic = float(residual @ np.linalg.solve(v, residual))
            dof = retained.size - p
            return 0.5 * (logdet_v + logdet_i + dof * np.log(max(quadratic / dof, np.finfo(float).tiny)))

        fit = minimize(reml_objective, np.zeros(active_candidates.size), method="L-BFGS-B",
                       bounds=[(-20.0, 20.0)] * active_candidates.size,
                       options={"maxiter": int(max_iter), "ftol": tol})
        q = np.exp(np.clip(fit.x, -30, 30))
        weights[active_candidates] = 1.0 / (1.0 + q)
        converged = bool(fit.success)
        objective = float(fit.fun)
    elif active_candidates.size:
        dof = n - trimmed.size - candidates.size + 1 - p
        if dof <= 0:
            raise ValueError("Not enough degrees of freedom for single-candidate VIOM estimation")
        t_values = np.full(active_candidates.size, np.nan)
        h_values = np.full(active_candidates.size, np.nan)
        residual_values = np.full(active_candidates.size, np.nan)
        scale_values = np.full(active_candidates.size, np.nan)
        for j, row in enumerate(active_candidates):
            included = np.sort(np.r_[clean, row])
            if included.size <= p or np.linalg.matrix_rank(design[included]) < p:
                raise ValueError(f"The baseline plus candidate row {row} is rank deficient")
            xi = design[included]
            beta_i = np.linalg.lstsq(xi, response[included], rcond=None)[0]
            residual = response - design @ beta_i
            residual_values[j] = residual[row]
            inverse_information = np.linalg.inv(xi.T @ xi)
            h_values[j] = float(design[row] @ inverse_information @ design[row])
            scale_values[j] = np.sqrt(float(residual[included] @ residual[included]) / dof)
            denom = scale_values[j] * np.sqrt(max(1.0 - h_values[j], np.finfo(float).tiny))
            t_values[j] = residual_values[j] / denom
        valid_t = np.isfinite(t_values) & (t_values**2 > 1)
        if cook:
            t_mle = np.sqrt((n - p) / n) * t_values
            t2 = t_mle**2
            h = h_values
            b = t2 * (n + 2 * h - 1) - 2 * h * (n - p)
            discriminant = t2 * (4 * n * h * (t2 - n + p) + (n - 1)**2 * t2)
            delta = np.sqrt(np.maximum(discriminant, 0))
            a = (1 - h) * (n - p - t2)
            with np.errstate(divide="ignore", invalid="ignore"):
                root1, root2 = (b + delta) / (2 * a), (b - delta) / (2 * a)
                q = np.maximum(root1, root2)
                estimated = 1.0 / q
            valid = valid_t & np.isfinite(estimated)
        else:
            t2 = t_values**2
            h = h_values
            denominator = (dof - t2) * (1.0 - h)
            with np.errstate(divide="ignore", invalid="ignore"):
                q = 1.0 + dof * (t2 - 1.0) / denominator
                estimated = 1.0 / q
            valid = valid_t & np.isfinite(estimated)
        weights[active_candidates[valid]] = np.clip(estimated[valid], 0.0, 1.0)
        converged, objective = True, np.nan
    else:
        converged, objective = True, np.nan

    if 0 < trsh < 1:
        weights[weights < trsh] = 0.0
    root_w = np.sqrt(weights)
    weighted_design = design * root_w[:, None]
    weighted_response = response * root_w
    if np.linalg.matrix_rank(weighted_design) < p:
        raise ValueError("The positive-weight rows do not identify a full-rank model")
    beta = np.linalg.lstsq(weighted_design, weighted_response, rcond=None)[0]
    return Result(method="VIOM", w=weights, beta=beta, dw=candidates,
                  trim=trimmed, excluded=excluded, mult=bool(mult), cook=bool(cook),
                  converged=converged, objective=objective, class_name="VIOM",
                  **{"class": "VIOM"})
