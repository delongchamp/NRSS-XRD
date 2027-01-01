"""Stdlib-only transformations shared by wheel builds and tutorial tools."""

from copy import deepcopy
from hashlib import sha256
import json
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
