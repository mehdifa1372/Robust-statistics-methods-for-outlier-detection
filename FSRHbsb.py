"""Return subset transitions and memberships from a heteroskedastic search."""
from .FSRHmdr import FSRHmdr


def FSRHbsb(y, X, Z, bsb, *, init=None, typeH="art", intercept=True,
            bsbsteps=None, random_state=None, maxiter=200, tol=1e-7):
    """Return ``(Un, BB)`` for a heteroskedastic forward search.

    ``Un`` lists entering rows and ``BB`` stores subset memberships at saved
    steps. Observation indices use zero-based Python indexing. ``bsb`` is
    interpreted on the complete-case data supplied to the search.
    """
    path = FSRHmdr(y, X, Z, bsb=bsb, init=init, typeH=typeH,
                   intercept=intercept, bsbsteps=bsbsteps,
                   random_state=random_state, maxiter=maxiter, tol=tol)
    return path.Un, path.BB
