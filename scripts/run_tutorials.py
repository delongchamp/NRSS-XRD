"""Run clean tutorial notebooks, verify saved outputs, or explicitly refresh them."""

import argparse
import json
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

from jupyter_client import KernelManager
import nbformat
from nbclient import NotebookClient

import NRSS_XRD
from NRSS_XRD import tutorials
from NRSS_XRD._notebook import clean_notebook, notebook_bytes, publication_digest


CHECKOUT = Path(__file__).resolve().parents[1]
SOURCE = CHECKOUT / "src/NRSS_XRD/data/tutorials"
_LINK = re.compile(r"\]\(([^)\s]+\.ipynb)(?:#[^)]+)?\)")
_EXAMPLE_INPUTS = {
    "17-p3ht-chloride.ipynb": ("chloride.csv", "lamella.cif"),
    "18-p3ht-backbone-tilt.ipynb": ("lamella.cif", "sulfur.csv"),
    "19-n2200-from-md.ipynb": ("anti.gro", "sulfur.csv", "syn.gro"),
    "20-pgbttt-ensemble.ipynb": ("chloride.csv", "lamella.cif", "perchlorate.csv"),
    "21-p3ht-dwba.ipynb": ("lamella.cif", "sulfur.csv"),
}


def original_inputs():
    for path in sorted(path for path in SOURCE.rglob("*") if path.suffix in {".cif", ".xyz"}):
        yield path.name.encode()
        yield path.read_bytes()
    style = SOURCE.parents[1] / "_tutorial_style.py"
    yield style.read_bytes()
    yield style.with_name("_tutorial_film.py").read_bytes()


def authored_inputs():
    catalog = json.loads((SOURCE / "index.json").read_bytes())
    original = tuple(original_inputs())
    examples = SOURCE.parent / "workflow_examples"
    manifest = json.loads((examples / "manifest.json").read_bytes())
    shared = []
    for name in ("_tutorial_style.py", "_tutorial_workflows.py"):
        path = SOURCE.parents[1] / name
        shared.extend((path.relative_to(CHECKOUT).as_posix().encode(), path.read_bytes()))
    result = {}
    for lesson in catalog:
        filename = lesson["filename"]
        if filename not in _EXAMPLE_INPUTS:
            result[filename] = original
            continue
        payloads = shared.copy()
        for name in _EXAMPLE_INPUTS[filename]:
            path = examples / name
            payloads.extend((path.relative_to(CHECKOUT).as_posix().encode(), path.read_bytes(),
                             manifest[name].encode()))
        result[filename] = tuple(payloads)
    return result


def publication_figures(document, names):
    figures = []
    for cell in document["cells"]:
        if cell["cell_type"] == "markdown":
            for target in _LINK.findall("".join(cell["source"])):
                if "://" not in target and target not in names:
                    raise ValueError(f"broken sibling link {target}")
        for output in cell.get("outputs", ()):
            data = output.get("data", {})
            if output["output_type"] == "error":
                raise ValueError(f"error output in {cell['id']}")
            if any(mime.startswith("image/") for mime in data):
                dense = "dense-png" in cell.get("metadata", {}).get("tags", [])
                if not data.get("image/png") or (not dense and not data.get("image/svg+xml")):
                    raise ValueError(f"expected {'PNG' if dense else 'SVG and PNG'} in {cell['id']}")
                figures.append((cell["id"], bool(data.get("image/svg+xml"))))
    if not figures:
        raise ValueError("no saved figures")
    return figures


def execute(document, working):
    # The probe runs in the kernel and is removed before publishing.
    probe = nbformat.v4.new_code_cell(
        f"import sys, NRSS_XRD\n"
        f"assert sys.executable == {sys.executable!r}\n"
        f"assert NRSS_XRD.__file__ == {NRSS_XRD.__file__!r}\n"
        f"assert NRSS_XRD.__version__ == {NRSS_XRD.__version__!r}"
    )
    metadata = document.metadata.copy()
    document.cells.insert(0, probe)
    with TemporaryDirectory(prefix="nrss-xrd-kernel-") as sockets:
        ipc = Path(sockets) / "zmq"
        manager = KernelManager(kernel_name="nrss-xrd-tutorial", transport="ipc", ip=str(ipc),
                                connection_file=f"{ipc}.json")
        client = NotebookClient(document, km=manager, startup_timeout=120, timeout=180,
                                resources={"metadata": {"path": str(working)}})
        env = {**os.environ, "IPYTHONDIR": str(Path(sockets) / "ipython")}
        client.execute(cleanup_kc=True, env=env)
    document.cells.pop(0)
    document.metadata = metadata
    for cell in document.cells:
        if cell.cell_type == "code" and cell.execution_count is not None:
            cell.execution_count -= 1
            for output in cell.outputs:
                if output.output_type == "execute_result":
                    output.execution_count -= 1
    return clean_notebook(json.loads(nbformat.writes(document)), keep_outputs=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    lessons = tutorials.list()
    lesson_ids = tuple(name.split("-", 1)[0] for name in lessons)
    parser.add_argument("--lesson", action="append", choices=lesson_ids)
    parser.add_argument("--html", action="store_true", help="Also render HTML using nbconvert")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--refresh", action="store_true", help="Replace the selected saved source notebooks")
    modes.add_argument("--check", action="store_true", help="Verify the saved notebooks and rerun clean copies")
    args = parser.parse_args()
    if args.html:
        from nbconvert import HTMLExporter

    destination = args.output.resolve()
    if args.refresh or args.check:
        if not SOURCE.is_dir() or destination.is_relative_to(SOURCE.parent):
            parser.error("use a source checkout and an output directory outside the package")
        expected = {p.name for p in SOURCE.glob("*.ipynb")}
        if expected != set(lessons):
            parser.error("source notebook filenames differ from the lesson index")
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        parser.error("output directory must be empty")
    paths = tutorials.copy(destination / "input")
    kernels = destination / "jupyter/kernels/nrss-xrd-tutorial"
    kernels.mkdir(parents=True)
    (kernels / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-IB", "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "NRSS-XRD tutorial", "language": "python",
    }))
    os.environ["JUPYTER_PATH"] = str(destination / "jupyter")
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    inputs = authored_inputs() if args.check or args.refresh else {}
    refreshed = {}
    for notebook in paths:
        if args.lesson and notebook.name.split("-", 1)[0] not in args.lesson:
            continue
        start = perf_counter()
        original = SOURCE / notebook.name
        raw = original.read_bytes() if args.check or args.refresh else None
        authored = json.loads(raw) if raw is not None else None
        if args.check:
            saved_figures = publication_figures(authored, lessons)
            if authored["metadata"].get("publication_sha256") != publication_digest(authored, inputs[notebook.name]):
                raise ValueError(f"{original.name} has stale published content. Run --refresh.")
        document = nbformat.read(notebook, as_version=4)
        nbformat.validate(document)
        working = destination / notebook.stem
        working.mkdir()
        executed = execute(document, working)
        figures = publication_figures(executed, lessons)
        if args.check and figures != saved_figures:
            raise ValueError(f"{original.name} changed its published figure cells")
        if authored is not None and clean_notebook(executed) != clean_notebook(authored):
            raise ValueError(f"{original.name} clean execution differs from the authored notebook")
        if args.refresh:
            executed["metadata"]["publication_sha256"] = publication_digest(executed, inputs[notebook.name])
            refreshed[original] = (raw, notebook_bytes(executed))
        (working / notebook.name).write_bytes(notebook_bytes(executed))
        if args.html:
            rendered, _ = HTMLExporter().from_filename(working / notebook.name)
            (working / f"{notebook.stem}.html").write_text(rendered, encoding="utf-8")
        print(f"PASS {notebook.name} ({perf_counter() - start:.2f} s, {len(figures)} figures)", flush=True)
    if refreshed and authored_inputs() != inputs:
        raise ValueError("shared inputs changed during refresh")
    for path, (raw, payload) in refreshed.items():
        with NamedTemporaryFile(dir=path.parent, delete=False) as staged:
            target = Path(staged.name)
            staged.write(payload)
        try:
            if path.read_bytes() != raw:
                raise ValueError(f"{path.name} changed during execution")
            target.chmod(path.stat().st_mode)
            target.replace(path)
        finally:
            target.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
