"""Detect regression outliers from a Forward Search monitoring path."""

from collections.abc import Mapping

import numpy as np

from .FSRbonfbound import FSRbonfbound
from .FSRenvmdr import FSRenvmdr


def _field(data, name):
    if isinstance(data, Mapping):
        return data[name]
    return getattr(data, name)


def FSRcore(INP, model="", options=None):
    """Apply the Forward Search signal rules to a precomputed regression path.

    ``INP`` must provide ``y``, ``X``, ``n``, ``p``, ``mdr``, ``init``,
    ``Un``, ``bb``, ``Bcoeff`` and ``S2``. ``options`` may contain
    ``bonflev``. The linear regression model (``model=""``) is supported;
    plotting, time-series, Bayesian and heteroskedastic model branches are
    outside this routine.

    Returns a mapping with the detected zero-based outlier indices, selected
    coefficients and scale, monitoring arrays, and exceedance counts.
    """
    if model not in (None, ""):
        raise NotImplementedError("FSRcore currently supports linear regression only (model='').")
    options = {} if options is None else options
    if not isinstance(options, Mapping):
        raise TypeError("options must be a mapping of option names to values")
    bonflev = options.get("bonflev")

    y = np.asarray(_field(INP, "y"), dtype=float).reshape(-1)
    X = np.asarray(_field(INP, "X"), dtype=float)
    n, p = int(_field(INP, "n")), int(_field(INP, "p"))
    mdr = np.asarray(_field(INP, "mdr"), dtype=float)
    init = int(_field(INP, "init"))
    Un = np.asarray(_field(INP, "Un"), dtype=float)
    bb = np.asarray(_field(INP, "bb"), dtype=float)
    Bcoeff = np.asarray(_field(INP, "Bcoeff"), dtype=float)
    S2 = np.asarray(_field(INP, "S2"), dtype=float)
    if y.size != n or X.shape != (n, p) or mdr.ndim != 2 or mdr.shape[1] < 2:
        raise ValueError("INP dimensions are inconsistent")
    if Bcoeff.ndim != 2 or S2.ndim != 2 or Bcoeff.shape[0] != S2.shape[0]:
        raise ValueError("Bcoeff and S2 must be monitoring matrices with matching rows")
    if mdr.shape[0] == 0 or np.any(np.diff(mdr[:, 0]) <= 0):
        raise ValueError("mdr must contain an increasing, nonempty search path")

    mdr = mdr[mdr[:, 0] >= init]
    steps = mdr[:, 0].astype(int)
    if steps.size == 0:
        raise ValueError("mdr contains no rows at or after init")
    step_to_row = {int(step): i for i, step in enumerate(steps)}
    signal_at = None
    detected_step = None
    nout = None

    if bonflev is None:
        probs = np.array([0.99, 0.999, 0.9999, 0.99999, 0.01, 0.5, 0.00001])
        env_all = FSRenvmdr(n, p, init=init, prob=probs)
        env = {int(row[0]): row[1:] for row in env_all if int(row[0]) in step_to_row}
        if not all(int(m) in env for m in steps):
            raise ValueError("mdr steps must lie in the theoretical envelope range [init, n-1]")
        g = np.vstack([env[int(m)] for m in steps])
        value = mdr[:, 1]
        below1 = value < g[:, 4]
        above = [value > g[:, j] for j in (0, 1, 2, 3)]
        nout = np.array([[1, 99, 999, 9999, 99999],
                         [np.count_nonzero(below1), *(np.count_nonzero(v) for v in above)]], dtype=int)
        no_false_signal = bool(nout[1, 3] >= 10)
        final_part = n - int(np.floor(13 * np.sqrt(n / 200)))
        candidate = None
        i = 2
        while i < len(steps):
            m = steps[i]
            if m < final_part and i + 1 < len(steps):
                signal = ((value[i] > g[i, 2] and value[i + 1] > g[i + 1, 2]
                           and value[i - 1] > g[i - 1, 2])
                          or value[i] > g[-1, 0] or value[i] > g[i, 3])
                validated = no_false_signal or value[i] > g[-1, 0]
            elif i < len(steps) - 2:
                c1 = value[i] > g[i, 1] and value[i + 1] > g[i + 1, 1] and value[i - 1] > g[i - 1, 0]
                c2 = value[i - 1] > g[i - 1, 1] and value[i] > g[i, 1] and value[i + 1] > g[i + 1, 0]
                signal = c1 or c2 or value[i] > g[-1, 0] or value[i] > g[i, 3]
                validated = True
            elif i == len(steps) - 2 and (value[i] > g[i, 1] or value[i] > g[-1, 0]):
                signal, validated = True, True
            elif i == len(steps) - 1 and value[i] > g[i, 0]:
                signal, validated = True, True
            else:
                signal, validated = False, no_false_signal

            if signal:
                mdag = int(m)
                if mdag >= n - 2:
                    validated = True
                elif i + 1 < len(steps):
                    validated = validated or bool(
                        value[i] > g[i, 3] and value[i - 1] > g[i - 1, 3]
                        and value[i + 1] > g[i + 1, 3])
                later = np.arange(i + 1, min(i + 32, len(steps)))
                validated = validated or np.count_nonzero(value[later] < g[later, 4]) >= 2
                if not validated:
                    one_step = FSRenvmdr(mdag + 1, p, init=mdag, prob=[0.01])
                    validated = bool(value[i] >= one_step[0, 1])
                if validated:
                    candidate = (i, 1)
                    no_false_signal = True
                    break
            i += 1

        if candidate is not None:
            i, signal = candidate
            detected_step = int(steps[i])
            # Re-superimpose envelopes to identify the largest homogeneous subset.
            tr = n
            subset_validation = False
            for trial in range(max(init + 1, detected_step - 1), n + 1):
                env_trial = FSRenvmdr(trial, p, init=init, prob=[0.99, 0.999, 0.01, 0.5])
                common = min(len(env_trial), len(mdr))
                start = max(i - 1, 0)
                stop_row = None
                for k in range(start, common):
                    if k >= common - 2 and mdr[k, 1] > env_trial[k, 1]:
                        stop_row = k
                        break
                    if k < common - 2 and mdr[k, 1] > env_trial[k, 2]:
                        stop_row = k
                        break
                if stop_row is not None:
                    tr = trial
                    # If the path dips below its 1% envelope after an earlier
                    # exceedance, use the local peak to separate overlapping groups.
                    after = np.arange(stop_row + 1, common)
                    low_rows = after[env_trial[after, 3] > mdr[after, 1]]
                    if steps[stop_row] < trial - 1 and low_rows.size:
                        low_row = int(low_rows[0])
                        peak_row = i + int(np.argmax(mdr[i:low_row + 1, 1]))
                        tr = int(steps[peak_row]) + 1
                        subset_validation = True
                    break
            ndecl = max(0, n - tr + (1 if subset_validation else 0))
        else:
            ndecl = 0
    else:
        level = float(bonflev)
        if level < 1:
            if not 0 < level:
                raise ValueError("bonflev must be positive")
            bounds = FSRbonfbound(n, p, init=init, prob=[level])
            bound_by_step = {int(row[0]): row[1] for row in bounds}
            signal_rows = [i for i, m in enumerate(steps) if m in bound_by_step and mdr[i, 1] > bound_by_step[m]]
        else:
            signal_rows = [i for i, m in enumerate(steps) if mdr[i, 1] > level]
        signal_at = signal_rows[0] if signal_rows else None
        detected_step = int(steps[signal_at]) if signal_at is not None else None
        ndecl = n - int(steps[signal_at]) if signal_at is not None else 0

    ndecl = int(np.clip(ndecl, 0, n - init))
    if ndecl:
        # BB columns span init..n; each column stores member row indices and NaN elsewhere.
        column = n - ndecl - init
        if column < 0 or column >= bb.shape[1]:
            raise ValueError("bb must include the subset membership column for the selected step")
        members = bb[:, column]
        outliers = np.flatnonzero(np.isnan(members))
        # Keep duplicate observations together, as in the original procedure.
        good = np.setdiff1d(np.arange(n), outliers)
        if outliers.size and good.size:
            xy = np.column_stack((X, y))
            duplicates = np.any(np.all(xy[good, None, :] == xy[outliers][None, :, :], axis=2), axis=1)
            outliers = np.unique(np.concatenate((outliers, good[duplicates])))
        ndecl = min(n - init, int(outliers.size))
        row = min(n - ndecl - init, Bcoeff.shape[0] - 1, S2.shape[0] - 1)
        beta = Bcoeff[row, 1:] if Bcoeff.shape[1] == p + 1 else Bcoeff[row]
        variance_col = 1 if S2.shape[1] > 1 else 0
        scale = float(np.sqrt(S2[row, variance_col]))
        outliers_value = outliers.astype(int)
    else:
        beta = Bcoeff[-1, 1:] if Bcoeff.shape[1] == p + 1 else Bcoeff[-1]
        variance_col = 1 if S2.shape[1] > 1 else 0
        scale = float(np.sqrt(S2[-1, variance_col]))
        outliers_value = np.nan

    result = {"ListOut": outliers_value, "outliers": outliers_value,
              "beta": np.asarray(beta).copy(), "scale": scale,
              "mdr": mdr.copy(), "Un": Un.copy(), "nout": nout,
                "signal_step": detected_step,
              "n_outliers": ndecl}
    return result
