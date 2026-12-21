"""Validate names supplied in an options mapping."""

from collections.abc import Mapping, Sequence


def chkoptions(options, user_options):
    """Raise ``ValueError`` if any requested option is absent from ``options``.

    ``options`` is a mapping of supported names to defaults; ``user_options``
    is an iterable of names supplied by the caller. Matching is case sensitive.
    """
    if not isinstance(options, Mapping):
        raise TypeError("options must be a mapping")
    if isinstance(user_options, (str, bytes)) or not isinstance(user_options, Sequence):
        try:
            user_options = list(user_options)
        except TypeError as exc:
            raise TypeError("user_options must be an iterable of names") from exc
    unknown = [name for name in user_options if name not in options]
    if unknown:
        raise ValueError("Nonexistent user option(s): " + ", ".join(map(str, unknown)))
