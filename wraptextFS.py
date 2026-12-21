"""Format long text into lines with controlled margins and comment prefixes."""
from numbers import Integral
import textwrap


def wraptextFS(str, *, width=None, startcolumn=None, endcolumn=None,
               firstline=False, comment=False, code=False):
    """Wrap text to a chosen line width with optional indentation and prefix.

    ``comment`` may be true for a percent prefix or a mapping with
    ``commentsign`` and ``startcolumn`` entries. Explicit newlines are kept
    as line boundaries; long words raise an error instead of being split.
    """
    if not isinstance(str, str):
        raise TypeError("str must be a string")
    start = 1 if startcolumn is None else startcolumn
    end = 75 if endcolumn is None else endcolumn
    line_width = 75 if width is None else width
    for name, value in (("startcolumn", start), ("endcolumn", end), ("width", line_width)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if startcolumn is not None and endcolumn is not None:
        line_width = end - start + 1
    elif width is not None and endcolumn is not None:
        start = max(1, end - line_width + 1)
    elif width is not None and startcolumn is not None:
        end = start + line_width - 1
    elif width is None:
        line_width = end - start + 1
    if line_width <= 0:
        raise ValueError("endcolumn must be greater than or equal to startcolumn")

    if isinstance(comment, dict):
        prefix = comment.get("commentsign", "%")
        if not isinstance(prefix, str):
            raise ValueError("comment commentsign must be a string")
        prefix_column = comment.get("startcolumn", 1)
        if isinstance(prefix_column, bool) or not isinstance(prefix_column, Integral) or prefix_column < 1:
            raise ValueError("comment startcolumn must be a positive integer")
        prefix = " " * (prefix_column - 1) + prefix
    else:
        prefix = "%" if comment else ""
    left = " " * max(start - 1 - len(prefix), 0)
    available = line_width - len(prefix) - len(left)
    if available < 1:
        raise ValueError("The selected width leaves no room for text")

    result = []
    for line_number, raw_line in enumerate(str.splitlines() or ([""] if str == "" else [])):
        leading = raw_line[:len(raw_line) - len(raw_line.lstrip())] if code else ""
        content = raw_line[len(leading):] if code else " ".join(raw_line.split())
        first_indent = "  " if firstline and line_number == 0 else ""
        initial = prefix + left + first_indent + leading
        subsequent = prefix + left + leading
        body_width = available - len(leading) - len(first_indent)
        if body_width < 1:
            raise ValueError("The indentation exceeds the available line width")
        if content == "":
            result.append(prefix + left)
            continue
        if any(len(word) > body_width for word in content.split()):
            raise ValueError("A word exceeds the available line width")
        chunks = textwrap.wrap(content, width=body_width, break_long_words=False,
                               break_on_hyphens=False, replace_whitespace=not code,
                               drop_whitespace=not code)
        for index, chunk in enumerate(chunks):
            result.append((initial if index == 0 else subsequent) + chunk)
    return "\n".join(result)
