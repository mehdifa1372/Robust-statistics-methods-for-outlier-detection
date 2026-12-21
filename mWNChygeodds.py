"""Recover relative Wallenius urn weights from target expected counts."""

from ._multivariate_wallenius import multivariate_wallenius_odds


def mWNChygeodds(mu, m, n):
    """Return weights whose Wallenius distribution has means ``mu``.

    The returned weights are relative and use the last finite positive color
    as the reference when possible. Boundary means yield zero or infinite
    limiting weights.
    """
    return multivariate_wallenius_odds(mu, m, n)
