"""List and copy the installed, unexecuted teaching notebooks."""

from importlib.resources import files
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def _directory():
    return files("NRSS_XRD").joinpath("data", "tutorials")


def list():
    """Return installed notebook filenames in lesson order."""
    return tuple(sorted(item.name for item in _directory().iterdir() if item.is_file() and item.name.endswith(".ipynb")))


def copy(destination, overwrite=False):
    """Copy the installed notebooks to a writable directory and return their paths.

    Files with matching names cause ``FileExistsError`` unless ``overwrite``
    is true. Every written notebook is staged in the destination filesystem
    before being published. No work is performed in the installed package.
    """
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a boolean")
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=True)
    targets = tuple(root / name for name in list())
    if not overwrite:
        for path in targets:
            if path.exists() or path.is_symlink():
                raise FileExistsError(path)
    with TemporaryDirectory(dir=root) as staging:
        prepared = Path(staging)
        for path in targets:
            (prepared / path.name).write_bytes(_directory().joinpath(path.name).read_bytes())
        published = []
        try:
            for path in targets:
                candidate = prepared / path.name
                if overwrite:
                    os.replace(candidate, path)
                else:
                    os.link(candidate, path)
                    published.append(path)
        except OSError:
            for path in published:
                if path.exists() and path.samefile(prepared / path.name):
                    path.unlink()
            raise
    return targets
