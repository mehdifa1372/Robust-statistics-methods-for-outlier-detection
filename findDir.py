"""Find directories recursively with optional include and exclude patterns."""
from fnmatch import fnmatch
from pathlib import Path


def _patterns(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    return [str(item) for item in value] if isinstance(value, (list, tuple, set)) else [str(value)]


def findDir(root, *, InclDir=None, ExclDir=None):
    """Return sorted absolute directory paths below ``root`` and the root itself.

    Patterns are matched against directory names and paths relative to root.
    Excluded directories are pruned from traversal.
    """
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(str(root))
    include, exclude = _patterns(InclDir), _patterns(ExclDir)
    found = [root]
    for current, dirs, _ in __import__("os").walk(root):
        current_path = Path(current)
        rel_current = current_path.relative_to(root)
        dirs[:] = sorted(d for d in dirs if not any(
            fnmatch(d, pattern) or fnmatch(str(rel_current / d), pattern)
            for pattern in exclude))
        for name in dirs:
            candidate = current_path / name
            rel = candidate.relative_to(root)
            if not include or any(fnmatch(name, p) or fnmatch(str(rel), p) for p in include):
                found.append(candidate)
    if include:
        found = [path for path in found if path == root or any(
            fnmatch(path.name, p) or fnmatch(str(path.relative_to(root)), p)
            for p in include)]
    return sorted(str(path) for path in found)
