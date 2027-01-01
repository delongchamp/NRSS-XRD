"""List and copy the installed, unexecuted teaching notebooks."""

from importlib.resources import files
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from ._notebook import clean_notebook, lesson_assets, lesson_names, notebook_bytes


def _directory():
    return files("NRSS_XRD").joinpath("data", "tutorials")


def list():
    """Return installed notebook filenames in lesson order."""
    return lesson_names(_directory())


def copy(destination, overwrite=False):
    """Copy the installed notebooks and their assets, returning the notebook paths.

    Files with matching names cause ``FileExistsError`` unless ``overwrite``
    is true. Every written notebook is staged in the destination filesystem
    together with the linked assets. No work is performed in the installed package.
    """
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a boolean")
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=True)
    source = _directory()
    catalog = lesson_assets(source)
    assets = tuple(sorted({asset for paths in catalog.values() for asset in paths}))
    names = (*catalog, *assets)
    directories = {}
    for name in names:
        path = root / name
        for parent in reversed(Path(name).parents):
            if parent == Path("."):
                continue
            directory = root / parent
            if directory.is_symlink():
                raise FileExistsError(directory)
            if directory.exists() and not directory.is_dir():
                raise NotADirectoryError(directory)
            directories[directory] = None
        if not overwrite and (path.exists() or path.is_symlink()):
            raise FileExistsError(path)
        if overwrite and not path.is_symlink() and path.is_dir():
            raise IsADirectoryError(path)
    with TemporaryDirectory(dir=root) as staging:
        prepared = Path(staging)
        for name in names:
            payload = source.joinpath(*name.split("/")).read_bytes()
            if name in catalog:
                payload = notebook_bytes(clean_notebook(json.loads(payload)))
            candidate = prepared / name
            candidate.parent.mkdir(parents=True, exist_ok=True)
            candidate.write_bytes(payload)
        published = []
        created = []
        try:
            for directory in directories:
                try:
                    directory.mkdir()
                    created.append(directory)
                except FileExistsError:
                    if directory.is_symlink() or not directory.is_dir():
                        raise
            for index, name in enumerate(names):
                path = root / name
                candidate = prepared / name
                stat = candidate.stat()
                backup = None
                if overwrite:
                    if path.exists() or path.is_symlink():
                        backup = prepared / f"backup-{index}"
                        os.link(path, backup, follow_symlinks=False)
                    os.replace(candidate, path)
                else:
                    os.link(candidate, path)
                published.append((path, backup, stat.st_dev, stat.st_ino))
        except OSError:
            for path, backup, device, inode in reversed(published):
                try:
                    stat = path.lstat()
                except FileNotFoundError:
                    continue
                if (stat.st_dev, stat.st_ino) == (device, inode):
                    if backup is None:
                        path.unlink()
                    else:
                        os.replace(backup, path)
            for directory in reversed(created):
                try:
                    directory.rmdir()
                except OSError:
                    pass
            raise
    return tuple(root / name for name in catalog)
