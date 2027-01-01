"""List and copy the installed, unexecuted teaching notebooks."""

from importlib.resources import files
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from ._notebook import clean_notebook, lesson_names, notebook_bytes


def _directory():
    return files("NRSS_XRD").joinpath("data", "tutorials")


def list():
    """Return installed notebook filenames in lesson order."""
    return lesson_names(_directory())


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
    for path in targets:
        if not overwrite and (path.exists() or path.is_symlink()):
            raise FileExistsError(path)
        if overwrite and not path.is_symlink() and path.is_dir():
            raise IsADirectoryError(path)
    with TemporaryDirectory(dir=root) as staging:
        prepared = Path(staging)
        for path in targets:
            document = json.loads(_directory().joinpath(path.name).read_bytes())
            (prepared / path.name).write_bytes(notebook_bytes(clean_notebook(document)))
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
