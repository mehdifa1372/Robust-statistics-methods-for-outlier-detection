"""Track loop progress with a counter shared through a temporary file."""
from pathlib import Path
import tempfile
import threading

from ._common import integer


class ProgressBar:
    """Count completed loop iterations across processes or worker copies.

    The counter file stores the planned number of iterations on its first
    line. Each call to :meth:`progress` appends one completion marker, so
    independently serialized copies can update the same counter file.

    Parameters
    ----------
    N : int
        Number of iterations to track.
    verbose : bool, default=True
        Display a terminal progress bar when updated.
    directory : path-like, optional
        Directory for the shared counter file. Defaults to the current
        working directory.
    """

    width = 50

    def __init__(self, N, *, verbose=True, directory=None):
        self.total = integer(N, "N")
        if not isinstance(verbose, bool):
            raise ValueError("verbose must be boolean")
        self.verbose = verbose
        self._lock = threading.Lock()
        parent = Path.cwd() if directory is None else Path(directory)
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="ascii", prefix="progressbar_", suffix=".txt",
                dir=parent, delete=False,
            ) as stream:
                self.fname = Path(stream.name)
                stream.write(f"{self.total}\n")
        except OSError as exc:
            raise OSError(f"Unable to create progress counter in {parent}") from exc
        self._stopped = False
        if self.verbose:
            print("  0%[>" + " " * self.width + "]")

    def progress(self):
        """Record one completed iteration and return the percent complete."""
        if self._stopped or not self.fname.exists():
            raise FileNotFoundError(f"Progress counter {self.fname} is unavailable")
        with self._lock:
            with self.fname.open("a", encoding="ascii") as stream:
                stream.write("1\n")
            with self.fname.open("r", encoding="ascii") as stream:
                lines = sum(1 for _ in stream)
        percent = (lines - 1) / self.total * 100
        if self.verbose:
            filled = round(percent * self.width / 100)
            print("\b" * (self.width + 9) + "\n"
                  + f"{percent:3.0f}%[" + "=" * filled + ">"
                  + " " * (self.width - filled) + "]")
        return percent

    def stop(self):
        """Remove the shared counter file, finish the display, and return 100."""
        if not self._stopped:
            self.fname.unlink()
            self._stopped = True
        if self.verbose:
            print("\b" * (self.width + 9) + "\n100%[" + "=" * (self.width + 1) + "]")
        return 100

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()
        return False
