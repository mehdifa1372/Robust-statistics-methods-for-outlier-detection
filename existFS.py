"""Check whether a file or importable module is available on Python paths."""
from functools import lru_cache
from importlib.machinery import EXTENSION_SUFFIXES
import os
from pathlib import Path
import sys


def existFS(FileName):
    """Return whether ``FileName`` resolves to a file on the active search paths.

    Exact paths and bare filenames are accepted. Bare names are searched in
    the current directory and ``sys.path``; common Python module suffixes are
    tried when the name has no suffix. Results are cached against the current
    path configuration.
    """
    if not isinstance(FileName, (str, os.PathLike)):
        raise ValueError("FileName must be a string or path-like value")
    name = os.fspath(FileName)
    if not name:
        raise ValueError("FileName cannot be empty")
    return _cached_exists(name, tuple(sys.path), os.getcwd(), tuple(EXTENSION_SUFFIXES))


@lru_cache(maxsize=1024)
def _cached_exists(name, search_path, current_directory, extension_suffixes):
    path = Path(name).expanduser()
    has_path = path.is_absolute() or path.parent != Path(".")
    candidates = [path] if has_path else []
    if not path.suffix:
        candidates.extend(path.with_name(path.name + suffix)
                          for suffix in (".py", ".pyc", *extension_suffixes))
    roots = (current_directory, *search_path)
    for candidate in candidates:
        if candidate.is_file():
            return True
        if not has_path:
            for root in roots:
                if (Path(root or current_directory) / candidate).is_file():
                    return True
    if not has_path:
        for root in roots:
            base = Path(root or current_directory)
            if (base / name).is_file():
                return True
    return False
