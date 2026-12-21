"""Rank GPCM clustering solutions and summarize parameter stability."""
import numpy as np

from ._common import Result, integer
from .FowlkesMallowsIndex import FowlkesMallowsIndex
from .RandIndexFS import RandIndexFS


def _field(obj, name):
    if isinstance(obj, dict):
        if name not in obj:
            raise ValueError(f"IC is missing required field {name!r}")
        return obj[name]
    if not hasattr(obj, name):
        raise ValueError(f"IC is missing required field {name!r}")
    return getattr(obj, name)


def _score(a, b, rand):
    if rand:
        return float(RandIndexFS(a, b).AR)
    return float(FowlkesMallowsIndex(a, b).ABk)


def tclustICsolGPCM(IC, *, whichIC="MIXMIX", NumberOfBestSolutions=5,
                    ThreshRandIndex=0.7, Rand=True):
    """Extract low-criterion GPCM solutions and adjacent stability regions.

    ``IC`` supplies 3D arrays over ``kk``, ``ccdet`` and ``ccshw`` and the
    associated assignment arrays. The output contains ranked records, pairwise
    partition similarities, and selected assignments. Plotting and display
    controls are omitted.
    """
    if whichIC not in {"ALL", "MIXMIX", "MIXCLA", "CLACLA"}:
        raise ValueError("whichIC must be ALL, MIXMIX, MIXCLA, or CLACLA")
    count = integer(NumberOfBestSolutions, "NumberOfBestSolutions")
    threshold = float(ThreshRandIndex)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("ThreshRandIndex must lie in [0, 1]")
    if not isinstance(Rand, (bool, np.bool_)):
        raise ValueError("Rand must be boolean")
    kk = np.asarray(_field(IC, "kk"), dtype=int).reshape(-1)
    cdet = np.asarray(_field(IC, "ccdet"), dtype=float).reshape(-1)
    cshw = np.asarray(_field(IC, "ccshw"), dtype=float).reshape(-1)
    if not kk.size or not cdet.size or not cshw.size:
        raise ValueError("IC parameter vectors must be nonempty")

    requested = ["MIXMIX", "MIXCLA", "CLACLA"] if whichIC == "ALL" else [whichIC]
    output = Result(method="tclustICsolGPCM", kk=kk, ccdet=cdet, ccshw=cshw,
                    alpha=_field(IC, "alpha"))
    rand = bool(Rand)
    for name in requested:
        criterion = np.asarray(_field(IC, name), dtype=float)
        if criterion.shape != (kk.size, cdet.size, cshw.size):
            raise ValueError(f"IC.{name} must have shape (len(kk), len(ccdet), len(ccshw))")
        label_key = "IDXCLA" if name == "CLACLA" else "IDXMIX"
        labels = np.asarray(_field(IC, label_key), dtype=object)
        if labels.shape[:3] != criterion.shape or labels.ndim not in (3, 4):
            raise ValueError(f"IC.{label_key} must have one assignment vector per criterion cell")

        def assignment_at(index):
            value = labels[index]
            value = np.asarray(value)
            if value.ndim > 1 and value.dtype == object:
                value = np.asarray(value.tolist())
            return value.reshape(-1)

        work = criterion.copy()
        records = []
        selected_labels = []
        selected_status = []
        selected_positions = []
        for _ in range(count):
            finite = np.isfinite(work)
            if not finite.any():
                break
            pos = np.unravel_index(np.argmin(np.where(finite, work, np.inf)), work.shape)
            ki, di, si = map(int, pos)
            assignment = assignment_at(pos)
            competitors = np.delete(work[:, di, si], ki)
            best_sets = {"cdet": {di}, "cshw": {si}}
            if kk.size > 1:
                for axis, fixed, coordinate, length in (("cdet", si, di, cdet.size),
                                                        ("cshw", di, si, cshw.size)):
                    for direction in (-1, 1):
                        j = coordinate + direction
                        while 0 <= j < length:
                            cell = work[ki, j, fixed] if axis == "cdet" else work[ki, fixed, j]
                            row = work[:, j, fixed] if axis == "cdet" else work[:, fixed, j]
                            other = np.delete(row, ki)
                            other = other[np.isfinite(other)]
                            if not np.isfinite(cell) or not other.size or cell >= other.min():
                                break
                            best_sets[axis].add(j)
                            j += direction

            stable_sets = {axis: set(values) for axis, values in best_sets.items()}
            for axis, fixed, center, length in (("cdet", si, di, cdet.size),
                                                ("cshw", di, si, cshw.size)):
                for direction in (-1, 1):
                    current = center
                    while True:
                        nxt = current + direction
                        if not 0 <= nxt < length:
                            break
                        if axis == "cdet":
                            left = assignment_at((ki, current, fixed))
                            right = assignment_at((ki, nxt, fixed))
                        else:
                            left = assignment_at((ki, fixed, current))
                            right = assignment_at((ki, fixed, nxt))
                        if _score(left, right, rand) < threshold:
                            break
                        stable_sets[axis].add(nxt)
                        current = nxt

            spurious = any(status == "true" and _score(assignment, old, rand) > threshold
                           for status, old in zip(selected_status, selected_labels))
            status = "spurious" if spurious else "true"
            record = {
                "k": int(kk[ki]), "cdet": float(cdet[di]),
                "best_ccdet": cdet[sorted(best_sets["cdet"])].copy(),
                "stable_ccdet": cdet[sorted(stable_sets["cdet"])].copy(),
                "status": status, "cshw": float(cshw[si]),
                "best_ccshw": cshw[sorted(best_sets["cshw"])].copy(),
                "stable_ccshw": cshw[sorted(stable_sets["cshw"])].copy(),
                "idx": assignment.copy(), "criterion": float(criterion[pos]),
            }
            records.append(record)
            selected_labels.append(assignment)
            selected_status.append(status)
            selected_positions.append(pos)
            # Prevent adjacent parameter cells with the same winning k from
            # reappearing as duplicate best solutions.
            for dpos in best_sets["cdet"]:
                for spos in best_sets["cshw"]:
                    work[ki, dpos, spos] = np.inf
            work[pos] = np.inf

        similarity = np.eye(len(records))
        for i in range(len(records)):
            for j in range(i):
                similarity[i, j] = similarity[j, i] = _score(
                    selected_labels[i], selected_labels[j], rand)
        prefix = "MIXCL" if name == "MIXCLA" else name
        output[f"{prefix}bs"] = records
        output[f"{prefix}bsari"] = similarity
        output[f"{prefix}bsIDX"] = (np.column_stack(selected_labels) if selected_labels
                                    else np.empty((0, 0), dtype=int))
    return output
