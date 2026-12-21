"""Collect Bayesian regression diagnostics along the Forward Search path."""

import numpy as np

from ._common import Result
from ._input_checks import _design
from .FSRBmdr import FSRBmdr
from .regressB import regressB


def FSRBeda(y, X, beta0=None, R=None, tau0=1e-6, n0=1, *, bsb=None,
            init=None, intercept=True, conflev=0.95):
    """Monitor Bayesian regression residual, leverage, and posterior paths.

    Plotting is omitted. Observation and subset indices are zero-based.
    Posterior intervals use ``conflev`` and are conditional on each search
    subset. ``LEV`` has one reserved final row for compatibility with the
    FSDA output shape; its entries are NaN.
    """
    confidence = float(conflev)
    if not np.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("conflev must lie in (0, 1)")
    response, design, n, p = _design(y, X, intercept, False,
                                     remove_duplicate_constants=False)
    prior_mean = np.zeros(p) if beta0 is None else np.asarray(beta0, dtype=float).reshape(-1)
    prior_info = np.eye(p) if R is None else np.asarray(R, dtype=float)
    path = FSRBmdr(response, design, prior_mean, prior_info, tau0, n0,
                   bsb=bsb, init=init, intercept=False, bsbsteps=None)
    steps = np.arange(int(path.mdr[0, 0]), n+1)
    init_step = int(steps[0])
    k = steps.size

    residual_path = np.full((n, k), np.nan)
    leverage_path = np.full((n+1, k), np.nan)
    mdr = np.full((max(0, n-init_step), 3), np.nan)
    if mdr.size:
        mdr[:, 0] = np.arange(init_step, n)
    msr = np.full((k, 32), np.nan)
    msr[:, 0] = steps
    cook = np.full((k, 2), np.nan)
    cook[:, 0] = steps
    coefficients = np.full((k, p+1), np.nan)
    coefficients[:, 0] = steps
    gamma = np.full((k, 3), np.nan)
    gamma[:, 0] = steps
    variance = np.full((k, 3), np.nan)
    variance[:, 0] = steps
    pvalues = np.full((k, p+1), np.nan)
    pvalues[:, 0] = steps
    hpd_beta = np.full((k, 2, p), np.nan)
    hpd_tau = np.full((k, 3), np.nan)
    hpd_sigma = np.full((k, 3), np.nan)
    odds = np.full((k, p+1), np.nan)
    odds[:, 0] = steps
    model_probability = np.full((k, p+1), np.nan)
    model_probability[:, 0] = steps
    covariance_path = np.full((p, p, k), np.nan)

    for col, m in enumerate(steps):
        subset = np.flatnonzero(np.isfinite(path.BB[:, col]))
        model = regressB(response, design, prior_mean, prior_info, tau0, n0,
                         intercept=False, bsb=subset, stats=True,
                         conflev=(confidence,))
        beta = np.asarray(model.beta1)
        raw_residual = response - design @ beta
        precision_inverse = np.asarray(model.covbeta1) * float(model.tau1)
        leverage = np.einsum("ij,jk,ik->i", design, precision_inverse, design)
        leverage_path[:n, col] = leverage
        internal = np.zeros(n, dtype=bool)
        internal[subset] = True
        residual = np.full(n, np.nan)
        residual[~internal] = np.asarray(model.res)[~internal, 1]
        internal_denom = np.sqrt(float(model.sigma21) * np.maximum(
            1-leverage[subset], np.finfo(float).eps))
        residual[subset] = raw_residual[subset] / internal_denom
        residual_path[:, col] = residual

        coefficients[col, 1:] = beta
        gamma[col, 1:] = (float(model.a1), float(model.b1))
        variance[col, 1:] = (float(model.sigma21), float(model.tau1))
        pvalues[col, 1:] = np.asarray(model.Bpval).reshape(-1)
        odds[col, 1:] = np.asarray(model.postodds).reshape(-1)
        model_probability[col, 1:] = np.asarray(model.modelprob).reshape(-1)
        covariance_path[:, :, col] = np.asarray(model.covbeta1)
        hpd_beta[col, 0, :] = np.asarray(model.beta1HPD)[:, 0]
        hpd_beta[col, 1, :] = np.asarray(model.beta1HPD)[:, 1]
        hpd_tau[col, 1:] = np.asarray(model.tau1HPD).reshape(-1, 2)[0]
        hpd_sigma[col, 1:] = np.asarray(model.sigma21HPD).reshape(-1, 2)[0]

        ordered_inside = np.sort(np.abs(residual[subset]))[::-1]
        count = min(30, ordered_inside.size)
        if count:
            msr[col, 1:1+count] = ordered_inside[:count]
        safe_leverage = np.maximum(1-leverage[subset], np.finfo(float).eps)
        cook[col, 1] = np.max((residual[subset]**2 * leverage[subset]) /
                               (p * safe_leverage**2)) if subset.size else np.nan
        if m < n:
            outside = np.flatnonzero(~internal)
            order = np.argsort(np.abs(residual[outside]), kind="stable")
            if outside.size:
                selected = outside[order[0]]
                mdr[m-init_step, 1] = residual[selected]
                if outside.size > 1:
                    mdr[m-init_step, 2] = residual[outside[order[1]]]

    return Result(RES=residual_path, LEV=leverage_path, BB=path.BB,
                  mdrB=mdr, msrB=msr, Coo=cook, beta1=coefficients,
                  Gam=gamma, covbeta1=covariance_path, S21=variance,
                  Bpval=pvalues, beta1HPD=hpd_beta, tau1HPD=hpd_tau,
                  sigma21HPD=hpd_sigma, postodds=odds,
                  modelprob=model_probability, Un=path.Un,
                  y=response.copy(), X=design.copy(), bs=path.bs,
                  class_="FSRBeda", **{"class": "FSRBeda"})
