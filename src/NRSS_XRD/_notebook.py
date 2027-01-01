"""Stdlib-only transformations shared by wheel builds and tutorial tools."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import PurePosixPath
import re


_TRANSIENT = {"execution", "ExecuteTime", "widgets", "collapsed", "scrolled", "trusted"}
_SVG_DATE = re.compile(r"<dc:date>[^<]*</dc:date>")


def notebook_bytes(document):
    return (json.dumps(document, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode()


def clean_notebook(document, *, keep_outputs=False):
    """Preserve authored cells and remove transient execution metadata."""
    cleaned = deepcopy(document)
    for key in _TRANSIENT | {"publication_sha256"}:
        cleaned["metadata"].pop(key, None)
    for cell in cleaned["cells"]:
        for key in _TRANSIENT:
            cell["metadata"].pop(key, None)
        if cell["cell_type"] != "code":
            continue
        if not keep_outputs:
            cell["execution_count"] = None
            cell["outputs"] = []
            continue
        for output in cell["outputs"]:
            svg = output.get("data", {}).get("image/svg+xml")
            if svg is not None:
                text = "".join(svg)
                output["data"]["image/svg+xml"] = _SVG_DATE.sub("", text).splitlines(keepends=True)
    return cleaned


def publication_digest(document, inputs=()):
    """Fingerprint authored cells, published outputs and shared input files."""
    digest = sha256()
    for payload in (notebook_bytes(clean_notebook(document, keep_outputs=True)), *inputs):
        digest.update(len(payload).to_bytes(8, "little"))
        digest.update(payload)
    return digest.hexdigest()


def lesson_names(directory):
    catalog = json.loads(directory.joinpath("index.json").read_bytes())
    names = tuple(entry["filename"] for entry in catalog)
    if any(not re.fullmatch(rf"{i:02d}-[a-z0-9-]+\.ipynb", name) for i, name in enumerate(names, 1)):
        raise ValueError("tutorial filenames must be flat and numbered in order from 01")
    return names


def lesson_assets(directory):
    """Return the relative file dependencies declared for each lesson."""
    names = lesson_names(directory)
    catalog = json.loads(directory.joinpath("index.json").read_bytes())
    resources = {}
    for name, entry in zip(names, catalog, strict=True):
        paths = entry.get("assets", [])
        if not isinstance(paths, list):
            raise ValueError(f"{name} assets must be a list")
        for path in paths:
            if not isinstance(path, str) or not re.fullmatch(r"assets/(?:[\w.-]+/)*[\w.-]+", path):
                raise ValueError(f"{name} has an invalid asset path: {path!r}")
            if any(part in (".", "..") for part in path.split("/")):
                raise ValueError(f"{name} has an unsafe asset path: {path!r}")
        if len(paths) != len(set(paths)):
            raise ValueError(f"{name} has duplicate assets")
        resources[name] = tuple(paths)
    files = {PurePosixPath(path) for paths in resources.values() for path in paths}
    for path in files:
        if files.intersection(path.parents):
            raise ValueError(f"asset path has a file as a parent: {path}")
    return resources



def asset_input_bytes(directory, assets):
    """Return sorted relative names and bytes for the publication fingerprint."""
    return tuple(payload for name in sorted(assets)
                 for payload in (name.encode(), directory.joinpath(*name.split("/")).read_bytes()))
