"""Extract stable, distinct solutions from trimmed-clustering criteria."""

import numpy as np

from ._common import Result, integer
from .FowlkesMallowsIndex import FowlkesMallowsIndex
from .RandIndexFS import RandIndexFS


def _get(data, name):
    if isinstance(data, dict):
        return data[name]
    return getattr(data, name)


def _similarity(a, b, use_rand):
    if use_rand:
        return float(RandIndexFS(a, b).AR)
    return float(FowlkesMallowsIndex(a, b).ABk)


def _select(criteria, adjacent, labels, kk, cc, count, threshold, use_rand):
    work = np.asarray(criteria, dtype=float).T.copy()  # restriction rows, k columns
    selected = []
    status = []
    records = []
    for _ in range(count):
        finite = np.isfinite(work)
        if not finite.any():
            break
        masked = np.where(finite, work, np.inf)
        c_pos, k_pos = np.unravel_index(np.argmin(masked), masked.shape)
        best_value = float(work[c_pos, k_pos])
        work[c_pos, k_pos] = np.inf

        other_k = np.delete(work, k_pos, axis=1)
        outside_best_k = float(np.min(other_k)) if other_k.size else np.inf
        best_positions = {int(c_pos)}
        # Extend the best criterion across neighboring restriction values
        # when labels are stable and the competing k has a worse criterion.
        for pos in range(c_pos + 1, len(cc)):
            if adjacent[k_pos, pos] > threshold and work[pos, k_pos] < outside_best_k:
                best_positions.add(pos)
                work[pos, k_pos] = np.inf
            else:
                break
        for pos in range(c_pos - 1, -1, -1):
            if adjacent[k_pos, pos + 1] > threshold and work[pos, k_pos] < outside_best_k:
                best_positions.add(pos)
                work[pos, k_pos] = np.inf
            else:
                break

        if k_pos == 0:
            stable_positions = set(range(len(cc)))
            work[:, k_pos] = np.inf
        else:
            stable_positions = set(best_positions)
            left = min(best_positions)
            right = max(best_positions)
            pos = left - 1
            while pos >= 0 and adjacent[k_pos, pos + 1] > threshold:
                stable_positions.add(pos)
                work[pos, k_pos] = np.inf
                pos -= 1
            pos = right + 1
            while pos < len(cc) and adjacent[k_pos, pos] > threshold:
                stable_positions.add(pos)
                work[pos, k_pos] = np.inf
                pos += 1

        record = {
            "k": int(kk[k_pos]),
            "c": float(cc[c_pos]),
            "criterion": best_value,
            "best_cc": np.asarray(cc[sorted(best_positions)], dtype=float),
            "stable_cc": np.asarray(cc[sorted(stable_positions)], dtype=float),
        }
        current = labels[k_pos][c_pos]
        is_spurious = any(
            status[j] == "true"
            and _similarity(labels[k_pos][c_pos], labels[old_k][old_c], use_rand) > threshold
            for j, (old_k, old_c) in enumerate(selected)
        )
        selected.append((k_pos, c_pos))
        status.append("spurious" if is_spurious else "true")
        record["status"] = status[-1]
        record["idx"] = np.asarray(current).copy()
        records.append(record)

    if not selected:
        return [], np.empty((0, 0)), np.empty((0, len(kk))), np.empty((0, len(kk)))
    pairwise = np.eye(len(selected))
    for i, (ki, ci) in enumerate(selected):
        for j in range(i):
            kj, cj = selected[j]
            pairwise[i, j] = pairwise[j, i] = _similarity(
                labels[ki][ci], labels[kj][cj], use_rand)
    idx_matrix = np.column_stack([labels[k][c] for k, c in selected])
    return records, pairwise, adjacent[:, 1:], idx_matrix


def tclustICsol(IC, *, whichIC="ALL", NumberOfBestSolutions=5,
                ThreshRandIndex=0.7, Rand=True):
    """Rank best solutions and report adjacent stability across restriction values.

    ``IC`` is the result mapping from :func:`tclustIC`. ``whichIC`` selects
    ``MIXMIX``, ``MIXCLA``, ``CLACLA``, or ``ALL``. Each ``*bs`` field is a
    list of solution mappings with ``k``, ``c``, ``best_cc``, ``stable_cc``,
    ``status``, and ``idx``. The ``*bsIDX`` fields collect the selected label
    vectors as columns. No plots are generated.
    """
    if whichIC not in {"ALL", "MIXMIX", "MIXCLA", "CLACLA"}:
        raise ValueError("whichIC must be ALL, MIXMIX, MIXCLA, or CLACLA")
    count = integer(NumberOfBestSolutions, "NumberOfBestSolutions")
    threshold = float(ThreshRandIndex)
    if count < 1 or not 0 <= threshold <= 1:
        raise ValueError("NumberOfBestSolutions must be positive and threshold in [0, 1]")
    kk = np.asarray(_get(IC, "kk"), dtype=int).reshape(-1)
    cc = np.asarray(_get(IC, "cc"), dtype=float).reshape(-1)
    criteria_by_name = {"MIXMIX": "MIXMIX", "MIXCLA": "MIXCLA", "CLACLA": "CLACLA"}
    label_by_name = {"MIXMIX": "IDXMIX", "MIXCLA": "IDXMIX", "CLACLA": "IDXCLA"}
    if whichIC == "ALL":
        requested = list(criteria_by_name)
    else:
        requested = [whichIC]

    result = Result(method="tclustICsol", kk=kk, cc=cc)
    use_rand = bool(Rand)
    for name in requested:
        criteria = np.asarray(_get(IC, criteria_by_name[name]), dtype=float)
        raw_labels = _get(IC, label_by_name[name])
        labels = [[np.asarray(raw_labels[i][j]).reshape(-1)
                   for j in range(len(cc))] for i in range(len(kk))]
        if criteria.shape != (len(kk), len(cc)) or len(labels) != len(kk):
            raise ValueError(f"IC fields for {name} do not match kk and cc")

        adjacent = np.ones((len(kk), len(cc)), dtype=float)
        for i, k in enumerate(kk):
            if k == 1:
                continue
            for j in range(1, len(cc)):
                adjacent[i, j] = _similarity(labels[i][j - 1], labels[i][j], use_rand)

        records, pairwise, adjacent_out, idx_matrix = _select(
            criteria, adjacent, labels, kk, cc, count, threshold, use_rand)
        result[f"{name}bs"] = records
        result[f"{name}bsari"] = pairwise
        result[f"{name}bsIDX"] = idx_matrix
        if name in {"MIXMIX", "MIXCLA"}:
            result["ARIMIX"] = adjacent_out
        else:
            result["ARICLA"] = adjacent_out
    return result
