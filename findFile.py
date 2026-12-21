"""Find files recursively with optional directory and filename patterns."""
from fnmatch import fnmatch
from pathlib import Path
from .findDir import _patterns


def findFile(root, *, InclDir=None, ExclDir=None, InclFiles="*", ExclFiles=None):
    """Return sorted absolute file paths matching the supplied glob patterns."""
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(str(root))
    include_dirs, exclude_dirs = _patterns(InclDir), _patterns(ExclDir)
    include_files = _patterns(InclFiles) or ["*"]
    exclude_files = _patterns(ExclFiles)
    results = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        parts = relative.parts[:-1]
        if any(any(fnmatch(part, pattern) for pattern in exclude_dirs) for part in parts):
            continue
        if include_dirs and not any(
            fnmatch(str(Path(*parts)), pattern) or any(fnmatch(part, pattern) for part in parts)
            for pattern in include_dirs
        ):
            continue
        if not any(fnmatch(path.name, pattern) for pattern in include_files):
            continue
        if any(fnmatch(path.name, pattern) for pattern in exclude_files):
            continue
        results.append(str(path))
    return sorted(results)
