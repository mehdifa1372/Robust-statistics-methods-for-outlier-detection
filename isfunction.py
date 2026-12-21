"""Locate Python functions by module or fully qualified name."""
import importlib
import importlib.util
import inspect


def isfunction(funstr):
    """Return ``(exists, location)`` for an importable Python function.

    A bare name first checks for a same-named function in this package, then
    in an importable top-level module. A dotted name such as ``numpy.mean``
    resolves the module and checks that its final attribute is callable.
    Built-in functions without a source file return ``(False, "")``.
    """
    if not isinstance(funstr, str) or not funstr.strip():
        raise ValueError("funstr must be a nonempty function name")
    name = funstr.strip()
    candidates = []
    if "." not in name and __package__:
        candidates.append((f"{__package__}.{name}", name))
    if "." in name:
        module_name, _, attribute = name.rpartition(".")
        candidates.append((module_name, attribute))
    else:
        candidates.append((name, name))

    for module_name, attribute in candidates:
        try:
            spec = importlib.util.find_spec(module_name)
        except (ImportError, ModuleNotFoundError, ValueError):
            spec = None
        if spec is None or not spec.origin:
            continue
        try:
            module = importlib.import_module(module_name)
            function = getattr(module, attribute, None)
        except Exception:
            continue
        if not callable(function):
            continue
        location = inspect.getsourcefile(function) or spec.origin
        if location:
            return True, location
    return False, ""
