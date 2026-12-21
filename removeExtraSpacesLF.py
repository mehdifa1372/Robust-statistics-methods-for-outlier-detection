"""Normalize whitespace while preserving meaningful punctuation and equation breaks."""
import re


def removeExtraSpacesLF(txt):
    """Remove redundant spaces and line feeds from a string.

    CR and CRLF endings are normalized to LF. Line feeds are retained after
    ``:``, ``;``, ``.``, and backslash, around LaTeX ``\\[``/``\\]`` display
    delimiters, and removed elsewhere. Remaining whitespace runs are reduced
    to one space; spaces adjacent to a retained line feed are removed.
    """
    if not isinstance(txt, str):
        raise TypeError("txt must be a string")
    if not txt:
        return ""
    text = txt.replace("\r\n", "\n").replace("\r", "\n")
    keep = set()
    for match in re.finditer(r"\n[ \t]*\\\[[ \t]*\n", text):
        keep.update(i for i in range(match.start(), match.end()) if text[i] == "\n")
    for match in re.finditer("\n", text):
        pos = match.start()
        before, after = text[:pos], text[pos + 1:]
        if re.search(r"[:;.\\][ \t]*$", before):
            keep.add(pos)
        if re.match(r"[ \t]*\\\]", after) or re.search(r"\\\][ \t]*$", before):
            keep.add(pos)

    text = "".join(char for i, char in enumerate(text)
                    if char != "\n" or i in keep)
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()
