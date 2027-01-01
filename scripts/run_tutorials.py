"""Execute the installed lessons in clean kernels and writable working directories."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from jupyter_client import KernelManager
import nbformat
from nbclient import NotebookClient

from NRSS_XRD import tutorials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    lessons = tutorials.list()
    lesson_ids = tuple(name.split("-", 1)[0] for name in lessons)
    assert lesson_ids == tuple(f"{i:02d}" for i in range(len(lessons)))
    parser.add_argument("--lesson", action="append", choices=lesson_ids)
    parser.add_argument("--html", action="store_true", help="Also render HTML using nbconvert")
    args = parser.parse_args()
    if args.html:
        from nbconvert import HTMLExporter

    destination = args.output.resolve()
    destination.mkdir(parents=True)
    paths = tutorials.copy(destination / "input")
    assert tuple(path.name for path in paths) == lessons
    kernels = destination / "jupyter/kernels/nrss-xrd-tutorial"
    kernels.mkdir(parents=True)
    (kernels / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "NRSS-XRD installed wheel", "language": "python",
    }))
    os.environ["JUPYTER_PATH"] = str(destination / "jupyter")
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("IPYTHONDIR", str(destination / "ipython"))
    for notebook in paths:
        if args.lesson and notebook.name.split("-", 1)[0] not in args.lesson:
            continue
        document = nbformat.read(notebook, as_version=4)
        nbformat.validate(document)
        code = [cell for cell in document.cells if cell.cell_type == "code"]
        assert code and all(not cell.outputs and cell.execution_count is None for cell in code)
        working = destination / notebook.stem
        working.mkdir()
        with TemporaryDirectory(prefix="nrss-xrd-kernel-") as sockets:
            ipc = Path(sockets) / "zmq"
            manager = KernelManager(kernel_name="nrss-xrd-tutorial", transport="ipc", ip=str(ipc),
                                    connection_file=f"{ipc}.json")
            client = NotebookClient(document, km=manager, timeout=180,
                                    resources={"metadata": {"path": str(working)}})
            executed = client.execute(cleanup_kc=True)
        nbformat.write(executed, working / notebook.name)
        if args.html:
            rendered, _ = HTMLExporter().from_notebook_node(executed)
            (working / f"{notebook.stem}.html").write_text(rendered, encoding="utf-8")
        print(f"PASS {notebook.name} ({len(code)} code cells)", flush=True)


if __name__ == "__main__":
    main()
