"""Select significant terms in a robust time-series model."""

import numpy as np

from ._common import Result, integer, probability
from .LTSts import LTSts


def LTStsVarSel(y, *, model=None, thPval=0.01, firstTestLS=False,
                nsamp=1000, random_state=None, max_iter=50, tol=1e-8,
                rew=True):
    """Remove the least significant term until all retained terms are significant.

    The initial fit uses ``LTSts``. On each step the retained design column
    with the largest coefficient p-value is removed and the model is refit.
    The constant term is retained when it is the only remaining term. The
    result contains the final ``estimate``, a ``reduced_model`` whose ``X``
    holds the selected design columns, a selection ``msg``, and the sequence
    of fits in ``history``.

    ``model`` accepts the same terms as ``LTSts``. Time-varying seasonal
    amplitudes and nonlinear residual autoregression are not supported by
    ``LTSts`` and therefore cannot be selected here.
    """
    threshold = probability(thPval, "thPval", inclusive=True)
    if not isinstance(firstTestLS, (bool, np.bool_)):
        raise ValueError("firstTestLS must be True or False")
    if firstTestLS:
        raise NotImplementedError("firstTestLS is not supported")
    nsamp = integer(nsamp, "nsamp", minimum=0)
    max_iter = integer(max_iter, "max_iter")
    specification = {} if model is None else dict(model)
    seasonal_spec = specification.get("seasonal", 0)
    if seasonal_spec is not None and np.size(seasonal_spec):
        seasonal_value = integer(seasonal_spec, "model.seasonal", minimum=0)
        if seasonal_value > 100:
            raise NotImplementedError(
                "LTStsVarSel does not select terms from nonlinear seasonal-amplitude models"
            )
    ar_lags = specification.get("ARp", None)
    if ar_lags is not None and np.size(ar_lags):
        raise NotImplementedError("variable selection with ARp terms is not supported")
    initial = LTSts(y, model=specification, nsamp=nsamp,
                    random_state=random_state, max_iter=max_iter, tol=tol,
                    rew=rew)
    design = np.asarray(initial.X, dtype=float)
    valid_rows = np.asarray(initial.valid, dtype=int)
    names = list(initial.coefficient_names)
    # LTSts may estimate on a subset of observations when AR terms are used.
    # Keep the full time rows and let its ordinary AR construction be disabled
    # after the first fit, since the lag columns are already in this design.
    retained = list(range(design.shape[1]))
    history = [initial]
    current = initial

    while len(retained) > 1:
        pvalues = np.asarray(current.B)[:, 3]
        if not np.isfinite(pvalues).any():
            break
        worst_local = int(np.nanargmax(pvalues))
        worst_pvalue = float(pvalues[worst_local])
        if worst_pvalue <= threshold:
            break
        retained.pop(worst_local)
        selected = design[np.ix_(valid_rows, retained)]
        # The design already contains the original trend, seasonal, covariate,
        # AR, and level-shift terms. Pass them as ordinary regressors so the
        # same columns remain stable as selection proceeds.
        reduced_spec = {"trend": 0, "seasonal": 0, "s": initial.model.get("s", 12),
                        "X": selected}
        response = np.asarray(y, dtype=float).reshape(-1)[valid_rows]
        current = LTSts(response, model=reduced_spec, nsamp=nsamp,
                        random_state=random_state, max_iter=max_iter, tol=tol,
                        rew=rew)
        history.append(current)

    final_pvalues = np.asarray(current.B)[:, 3]
    selected_names = [names[i] for i in retained]
    reduced_model = dict(specification)
    reduced_model.update({"trend": 0, "seasonal": 0,
                          "s": float(initial.model.get("s", 12)),
                          "X": design[:, retained].copy(),
                          "selected_terms": selected_names})
    if initial.lshift:
        reduced_model["lshift"] = 0
    if not len(retained):
        message = "No estimable terms remain."
    elif np.isfinite(final_pvalues).all() and np.all(final_pvalues <= threshold):
        message = "All retained terms meet the requested p-value threshold."
    else:
        message = "Selection stopped with terms whose p-values could not be assessed or reduced further."
    return Result(method="LTStsVarSel", estimate=current,
                  reduced_model=reduced_model, msg=message,
                  selected_terms=selected_names, history=history,
                  firstTestLS=bool(firstTestLS), thPval=threshold)
