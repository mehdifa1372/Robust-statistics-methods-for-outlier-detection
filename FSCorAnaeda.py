"""Run a forward search on contingency-table row profiles."""

import numpy as np

from ._common import Result, integer, probability
from .mahalCorAna import mahalCorAna


def FSCorAnaeda(N, *, bsb=None, conflev=0.99, init=None, plots=0, resc=True,
                msg=0, random_state=None):
    """Compute forward-search diagnostics for correspondence analysis.

    ``N`` is a nonnegative contingency table, or a result from
    :func:`mcdCorAna` containing the table, robust location and row weights.
    Each search step adds one unit of contingency-table mass; consequently,
    rows can be represented fractionally. The returned paths contain the
    weighted distances (``MAL``), row representation proportions (``BB``),
    minimum excluded distance (``mmd``), inertia (``ine``), locations
    (``Loc``), and entering row indices (``Un``). Indices are zero-based.

    ``plots`` and ``resc`` are accepted for compatibility; this numerical
    implementation does not create simulated envelopes or plots.
    """
    del conflev, plots, resc  # Used only by the omitted graphical envelope.
    is_result = isinstance(N, dict) and "N" in N
    if is_result:
        source = N
        table = np.asarray(source["N"], dtype=float)
        if "weights" in source:
            weights = np.asarray(source["weights"], dtype=float).reshape(-1)
        elif "bsb" in source:
            weights = np.zeros(table.shape[0])
            indices = np.asarray(source["bsb"], dtype=int).reshape(-1)
            if np.any(indices < 0) or np.any(indices >= table.shape[0]):
                raise ValueError("N.bsb contains an out-of-range row index")
            weights[indices] = 1.0
        else:
            weights = np.ones(table.shape[0])
        initial_loc = source.get("loc")
    else:
        source = None
        table = np.asarray(N, dtype=float)
        weights = None
        initial_loc = None
    if table.ndim != 2 or min(table.shape, default=0) < 2:
        raise ValueError("N must be a two-dimensional contingency table with at least two rows and columns")
    if not np.isfinite(table).all() or np.any(table < 0):
        raise ValueError("N must contain finite nonnegative counts")
    row_totals = table.sum(axis=1)
    col_totals = table.sum(axis=0)
    if np.any(row_totals <= 0) or np.any(col_totals <= 0):
        raise ValueError("Every row and column must have a positive marginal total")
    total = int(round(float(table.sum())))
    if total < 2:
        raise ValueError("The total contingency-table mass must be at least two")
    if not np.isclose(table.sum(), total, rtol=0, atol=1e-8):
        raise ValueError("The contingency-table total must be an integer")
    profiles = table / row_totals[:, None]
    mass_units = row_totals.astype(float)
    if is_result:
        if weights.shape != (table.shape[0],) or not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError("N.weights must contain one finite nonnegative weight per row")
        mass_units *= weights
        active = mass_units > 0
        if not np.any(active):
            raise ValueError("N.weights must retain positive contingency-table mass")
        if initial_loc is None:
            raise ValueError("An mcdCorAna result must provide loc")
        initial_loc = np.asarray(initial_loc, dtype=float).reshape(-1)
        if initial_loc.shape != (table.shape[1],) or not np.isfinite(initial_loc).all() or np.any(initial_loc <= 0):
            raise ValueError("N.loc must contain one positive finite profile coordinate per column")
    else:
        active = np.ones(table.shape[0], dtype=bool)

    # Initialize a fractionally weighted subset with approximately one fifth
    # of the total mass, following FSCorAnaeda's weighted row sampling.
    start_mass = int(round(total / 5))
    start_mass = max(1, min(start_mass, total - 1))
    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    if bsb is None or np.asarray(bsb).size == 0:
        if is_result:
            subset = np.flatnonzero(active)
            subset_mass = mass_units[subset]
            subset_weights = np.zeros(table.shape[0])
            subset_weights[subset] = weights[subset]
            if initial_loc is None:
                center = np.average(profiles[subset], axis=0, weights=subset_mass)
            else:
                center = initial_loc.copy()
            start_mass = max(1, min(int(round(subset_mass.sum())), total - 1))
        else:
            order = rng.permutation(table.shape[0])
            chosen = []
            remainder = float(start_mass)
            subset_weights = np.zeros(table.shape[0])
            for idx in order:
                if remainder <= 1e-12:
                    break
                take = min(float(row_totals[idx]), remainder)
                subset_weights[idx] = take / row_totals[idx]
                chosen.append(idx)
                remainder -= take
            subset = np.asarray(chosen, dtype=int)
            start_counts = table * subset_weights[:, None]
            center = start_counts.sum(axis=0) / start_mass
    else:
        raw_bsb = np.asarray(bsb)
        if raw_bsb.ndim != 1 or not np.issubdtype(raw_bsb.dtype, np.number):
            raise ValueError("bsb must be a vector of zero-based row indices")
        if not np.isfinite(raw_bsb.astype(float)).all() or np.any(raw_bsb != np.floor(raw_bsb)):
            raise ValueError("bsb must contain integer row indices")
        subset = raw_bsb.astype(int)
        if subset.size == 0 or np.unique(subset).size != subset.size or np.any(subset < 0) or np.any(subset >= table.shape[0]):
            raise ValueError("bsb must contain unique in-range row indices")
        if is_result and np.any(~active[subset]):
            raise ValueError("bsb cannot include rows with zero MCD weight")
        if is_result:
            subset_weights = np.zeros(table.shape[0])
            subset_weights[subset] = weights[subset]
            start_counts = table * subset_weights[:, None]
        else:
            subset_weights = np.zeros(table.shape[0])
            subset_weights[subset] = 1.0
            start_counts = table * subset_weights[:, None]
        start_mass = int(round(float(start_counts.sum())))
        if start_mass < 1 or start_mass >= total:
            raise ValueError("The initial subset must have positive mass smaller than the table total")
        center = start_counts.sum(axis=0) / start_counts.sum()

    if init is None:
        init = max(int(np.floor(total * 0.5)), table.shape[1])
    init = integer(init, "init")
    init = min(max(init, table.shape[1], int(np.ceil(start_mass))), total - 1)
    steps = np.arange(init, total + 1, dtype=int)
    nsteps = steps.size
    nrows = table.shape[0]
    MAL = np.full((nrows, nsteps), np.nan)
    BB = np.full((nrows, nsteps), np.nan)
    Loc = np.full((nsteps, table.shape[1] + 1), np.nan)
    Loc[:, 0] = steps
    mmd = np.column_stack((np.arange(init, total), np.full(max(total - init, 0), np.nan)))
    ine = np.column_stack((steps, np.full(nsteps, np.nan)))
    Un = np.full((max(total - init, 0), 11), np.nan)
    if Un.size:
        Un[:, 0] = np.arange(init + 1, total + 1)

    counts = table * subset_weights[:, None]
    subset_mask = subset_weights > 0
    for mm in range(start_mass, total + 1):
        if mm >= init:
            if center.size != table.shape[1] or np.any(center <= 0):
                raise ValueError("The current subset centroid has nonpositive profile coordinates")
            distances = np.sqrt(mahalCorAna(profiles, center))
            row_mass_in = counts.sum(axis=1)
            proportions = np.divide(row_mass_in, row_totals, out=np.zeros(nrows), where=row_totals > 0)
            col_mass_in = counts.sum(axis=0)
            expected = np.outer(row_mass_in, col_mass_in) / mm
            inertia = np.sum(np.divide((counts - expected) ** 2, expected,
                                       out=np.zeros_like(counts), where=expected > 0)) / mm
            BB[:, mm - init] = proportions
            MAL[:, mm - init] = distances * (row_totals / total)
            Loc[mm - init, 1:] = center
            ine[mm - init, 1] = inertia
        else:
            distances = np.sqrt(mahalCorAna(profiles, center))

        if mm >= total:
            break
        order = np.argsort(distances * mass_units, kind="stable")
        cumulative = np.cumsum(mass_units[order])
        target = mm + 1
        pos = int(np.searchsorted(cumulative, target, side="left"))
        if mm >= init:
            mmd[mm - init, 1] = distances[order[min(pos, nrows - 1)]]
        before = float(cumulative[pos - 1]) if pos > 0 else 0.0
        fraction = (target - before) / mass_units[order[pos]]
        new_weights = np.zeros(nrows)
        new_weights[order[:pos]] = 1.0
        new_weights[order[pos]] = min(1.0, max(0.0, fraction))
        new_counts = table * new_weights[:, None]
        # MCD weights define the supplied starting subset. Subsequent search
        # steps return to the original contingency-table row masses.
        counts = new_counts
        subset_mask_new = new_weights > 0
        entered = np.flatnonzero(subset_mask_new & ~subset_mask)
        if mm >= init and mm - init < Un.shape[0] and entered.size:
            Un[mm - init, 1:1 + min(entered.size, 10)] = entered[:10]
        subset_mask = subset_mask_new
        mass = counts.sum()
        if mass <= 0:
            raise ValueError("The forward-search subset has zero mass")
        center = counts.sum(axis=0) / mass

    result = Result(MAL=MAL, BB=BB, mmd=mmd, ine=ine, Un=Un, N=table.copy(),
                    Ntable=source.get("Ntable") if is_result else None,
                    Loc=Loc, Y=profiles, class_name="FSCorAnaeda")
    result["class"] = "FSCorAnaeda"
    return result
