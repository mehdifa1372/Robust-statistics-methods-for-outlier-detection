"""Simulate confidence envelopes for correspondence-analysis search paths."""

import numpy as np

from ._common import Result, integer
from .FSCorAnaeda import FSCorAnaeda
from .mcdCorAna import mcdCorAna
from .rcontFS import rcontFS


def FSCorAnaenv(N, *, init=None, prob=(0.01, 0.5, 0.99), nsimul=2000,
                msg=False, random_state=None, mcd_nsamp=300):
    """Estimate envelopes for minimum distance and inertia search paths.

    ``N`` is a contingency table or a mapping with ``N`` and optional
    ``NsimStore`` fields. Pre-generated tables may have shape
    ``(n_simulations, rows, columns)``, ``(rows, columns, n_simulations)``,
    or the MATLAB-style flattened shape ``(rows*columns, n_simulations)``
    (flattened tables are reshaped in column-major order). If no simulations
    are supplied, tables are generated under fixed observed row and column
    margins. The output contains ``MMDenv`` and ``INEenv`` arrays whose first
    columns are subset sizes and whose remaining columns are the requested
    empirical quantiles. No plots are produced.
    """
    source = N if isinstance(N, dict) else None
    table = np.asarray(source["N"] if source is not None else N, dtype=float)
    if table.ndim != 2 or min(table.shape, default=0) < 2:
        raise ValueError("N must be a two-dimensional contingency table with at least two rows and columns")
    if not np.isfinite(table).all() or np.any(table < 0):
        raise ValueError("N must contain finite nonnegative counts")
    total = int(round(float(table.sum())))
    if total < 2 or not np.isclose(table.sum(), total, rtol=0, atol=1e-8):
        raise ValueError("The contingency table must have a positive integer total")
    if np.any(table.sum(axis=1) <= 0) or np.any(table.sum(axis=0) <= 0):
        raise ValueError("Every row and column must have positive marginal mass")
    quantiles = np.asarray(prob, dtype=float).reshape(-1)
    if (quantiles.size == 0 or not np.isfinite(quantiles).all()
            or np.any(quantiles <= 0) or np.any(quantiles >= 1)
            or np.any(np.diff(quantiles) < 0)):
        raise ValueError("prob must contain increasing quantiles in (0, 1)")
    nsimul = integer(nsimul, "nsimul")
    mcd_nsamp = integer(mcd_nsamp, "mcd_nsamp")
    if not isinstance(msg, (bool, np.bool_)):
        raise ValueError("msg must be boolean")
    if init is None:
        init = int(np.floor(total * 0.6))
    init = integer(init, "init")
    init = max(init, table.shape[1])
    if init >= total:
        raise ValueError("init must be smaller than the total contingency-table mass")

    generator = (random_state if isinstance(random_state, np.random.Generator)
                 else np.random.default_rng(random_state))
    stored = None if source is None else source.get("NsimStore")
    simulations = []
    if stored is not None:
        values = np.asarray(stored, dtype=float)
        rows, cols = table.shape
        if values.ndim == 3 and values.shape[1:] == (rows, cols):
            simulations = [values[i] for i in range(values.shape[0])]
        elif values.ndim == 3 and values.shape[:2] == (rows, cols):
            simulations = [values[:, :, i] for i in range(values.shape[2])]
        elif values.ndim == 2 and values.shape[0] == rows * cols:
            simulations = [values[:, i].reshape((rows, cols), order="F")
                           for i in range(values.shape[1])]
        else:
            raise ValueError("NsimStore must have shape (B,I,J), (I,J,B), or (I*J,B)")
        if not simulations:
            raise ValueError("NsimStore must contain at least one simulated table")
    else:
        row_margins = np.rint(table.sum(axis=1)).astype(int)
        column_margins = np.rint(table.sum(axis=0)).astype(int)
        if row_margins.sum() != column_margins.sum():
            raise ValueError("Rounded row and column margins have different totals")
        for _ in range(nsimul):
            simulations.append(rcontFS(table.shape[0], table.shape[1],
                                       row_margins, column_margins,
                                       algorithm="144", random_state=generator).m144)

    mmd_paths, inertia_paths = [], []
    for b, simulated in enumerate(simulations):
        simulated = np.asarray(simulated, dtype=float)
        if (simulated.shape != table.shape or not np.isfinite(simulated).all()
                or np.any(simulated < 0)
                or not np.isclose(simulated.sum(), total, rtol=0, atol=1e-8)):
            raise ValueError(f"NsimStore table {b} has invalid shape, counts, or total")
        try:
            fit = mcdCorAna(simulated, nsamp=mcd_nsamp,
                            random_state=generator)
            raw = fit.raw
            forward_input = {"N": simulated, "loc": raw.loc, "bsb": raw.bsb}
            path = FSCorAnaeda(forward_input, init=init, msg=msg)
            mmd_paths.append(path.mmd[:, 1])
            inertia_paths.append(path.ine[:, 1])
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise ValueError(f"Forward-search envelope simulation {b} failed: {exc}") from exc

    mmd_values = np.column_stack(mmd_paths)
    inertia_values = np.column_stack(inertia_paths)
    mmd_order = np.sort(mmd_values, axis=1)
    inertia_order = np.sort(inertia_values, axis=1)
    order_index = np.clip(np.floor(quantiles * len(simulations) + 0.5).astype(int) - 1,
                          0, len(simulations) - 1)
    mmd_env = np.column_stack((np.arange(init, total), mmd_order[:, order_index]))
    inertia_env = np.column_stack((np.arange(init, total + 1), inertia_order[:, order_index]))
    return Result(MMDenv=mmd_env, INEenv=inertia_env,
                  nsimul=len(simulations), prob=quantiles,
                  init=init, n=total, class_name="FSCorAnaenv",
                  **{"class": "FSCorAnaenv"})
