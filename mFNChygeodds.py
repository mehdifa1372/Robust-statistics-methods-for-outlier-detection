"""Find Fisher noncentral hypergeometric weights from target means."""

from ._multivariate_fisher import multivariate_fisher_odds


def mFNChygeodds(mu, m, n):
    """Return color weights whose multivariate Fisher distribution has means ``mu``.

    Weights are normalized to the last finite positive color weight when that
    is possible. Colors with target means zero or equal to their population
    counts receive zero or infinite limiting weights.
    """
    return multivariate_fisher_odds(mu, m, n)
