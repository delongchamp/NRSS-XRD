import json
from pathlib import Path

import pytest

from NRSS_XRD import tutorials


def test_tutorials_packaged_copy_and_replace(tmp_path):
    files = tutorials.copy(tmp_path)
    assert len(files) == 21 and tuple(path.name for path in files) == tutorials.list()
    for i, path in enumerate(files, 1):
        assert path.name.startswith(f"{i:02d}-")
        lesson = json.loads(path.read_text())
        cells = [cell for cell in lesson["cells"] if cell["cell_type"] == "code"]
        assert cells and all(not row["outputs"] and row["execution_count"] is None for row in cells)
    original = files[0].read_bytes()
    files[0].write_text("local changes")
    with pytest.raises(FileExistsError):
        tutorials.copy(tmp_path)
    assert files[0].read_text() == "local changes"
    assert tutorials.copy(tmp_path, overwrite=True) == files
    assert files[0].read_bytes() == original


def test_cleaner_preserves_authored_content_and_is_idempotent():
    from NRSS_XRD._notebook import clean_notebook, publication_digest

    document = {
        "metadata": {"title": "Lesson", "widgets": {"state": "transient"}},
        "cells": [
            {"id": "figure", "cell_type": "markdown", "source": ["![a](attachment:a)"],
             "metadata": {"tags": ["caption"]}, "attachments": {"a": {"image/png": "YWJj"}}},
            {"id": "calc", "cell_type": "code", "source": ["print(2)"], "execution_count": 1,
             "metadata": {"execution": {}, "tags": ["test"]},
             "outputs": [{"output_type": "stream", "name": "stdout", "text": ["2"]}]},
        ],
    }
    clean = clean_notebook(document)
    assert clean_notebook(clean) == clean
    assert clean["cells"][0] == document["cells"][0]
    assert clean["metadata"] == {"title": "Lesson"}
    assert clean["cells"][1] == {
        "id": "calc", "cell_type": "code", "source": ["print(2)"], "execution_count": None,
        "metadata": {"tags": ["test"]}, "outputs": [],
    }
    fingerprint = publication_digest(document, [b"fixture"])
    assert publication_digest(document, [b"changed fixture"]) != fingerprint
    assert publication_digest(clean, [b"fixture"]) != fingerprint
    document["cells"][1]["source"] = ["print(3)"]
    assert publication_digest(document, [b"fixture"]) != fingerprint


def test_tutorial_copy_symlink_and_directory_collisions(tmp_path):
    target = tmp_path / "external"
    target.write_text("keep this")
    dest = tmp_path / "copy"
    dest.mkdir()
    names = tutorials.list()
    (dest / names[0]).symlink_to(target)
    with pytest.raises(FileExistsError):
        tutorials.copy(dest)
    (dest / names[-1]).mkdir()
    with pytest.raises(IsADirectoryError):
        tutorials.copy(dest, overwrite=True)
    assert (dest / names[0]).is_symlink()
    (dest / names[-1]).rmdir()
    paths = tutorials.copy(dest, overwrite=True)
    assert not paths[0].is_symlink()
    assert target.read_text() == "keep this"


def test_workflow_structure_and_optical_substitution(tmp_path):
    from importlib import resources
    from io import BytesIO

    import numpy as np

    from NRSS_XRD import Crystal, OpticalConstants
    from NRSS_XRD._tutorial_workflows import example_bytes, optical_table, structure_factors

    original = example_bytes("lamella.cif").decode()
    path = tmp_path / "alternative.cif"
    path.write_text(original.replace("_cell_length_a 16.80", "_cell_length_a 18.80"))
    baseline = tmp_path / "original.cif"
    baseline.write_text(original)
    a, b = [Crystal.from_file(p, x_hkl=[1, 0, 0], z_uvw=[0, 0, 1]) for p in (baseline, path)]
    np.testing.assert_allclose(a.fractional, b.fractional)
    assert 1 / np.linalg.norm(np.linalg.inv(a.cell_A)[0]) < 1 / np.linalg.norm(np.linalg.inv(b.cell_A)[0])
    assert not np.allclose(a.positions_A, b.positions_A)

    # A fractional site edit changes the signed amplitude. Changing only the
    # lattice scale above moves q but leaves the matching Bragg phase intact.
    text = original.splitlines()
    for i, line in enumerate(text):
        if line.startswith("S1 "):
            fields = line.split()
            fields[2] = "0.41721"
            text[i] = " ".join(fields)
    path.write_text("\n".join(text) + "\n")
    b = Crystal.from_file(path, x_hkl=[1, 0, 0], z_uvw=[0, 0, 1])
    first = b"energy_eV,S_f1,S_f2\n2465,12,0.2\n2480,10,1.2\n"
    newer = first.replace(b"2480,10,1.2", b"2480,11,1.7")
    energy, reflections = [2465, 2477.6], [[1, 0, 0], [-1, 0, 0]]

    def read(payload, **kwargs):
        return optical_table(BytesIO(payload), basis=kwargs.pop("basis", ("S",)),
                             kind="forward_total", **kwargs)

    def solve(motif, payload):
        return structure_factors(motif, {"C": OpticalConstants.constant(6 - .1j), "S": read(payload)},
                                 energy, reflections).values

    reference = solve(a, first)
    altered = solve(b, first)
    assert not np.allclose(altered, reference)
    assert not np.allclose(solve(b, newer), altered)
    assert not np.allclose(abs(altered[:, 0])**2, abs(altered[:, 1])**2)
    with pytest.raises(ValueError, match="absorptive"):
        read(first.replace(b"0.2", b"-0.2"))
    with pytest.raises(ValueError, match="columns"):
        read(first, basis=("u",))
    with pytest.raises(ValueError, match="units"):
        read(first, energy_unit="keV")
    with pytest.raises(ValueError, match="outside live support"):
        read(first).at([2481])
    with pytest.raises(ValueError, match="unmapped elements"):
        structure_factors(a, {"S": read(first)}, energy, reflections)

    fixture = tmp_path / "data/workflow_examples"
    fixture.mkdir(parents=True)
    installed = resources.files("NRSS_XRD").joinpath("data/workflow_examples")
    (fixture / "manifest.json").write_bytes(installed.joinpath("manifest.json").read_bytes())
    from NRSS_XRD import _tutorial_workflows
    from unittest.mock import patch
    with patch.object(_tutorial_workflows, "files", return_value=tmp_path):
        with pytest.raises(FileNotFoundError):
            example_bytes("lamella.cif")
        (fixture / "lamella.cif").write_text("damaged")
        with pytest.raises(ValueError, match="failed its SHA256 check"):
            example_bytes("lamella.cif")


@pytest.fixture
def linked_lessons(tmp_path, monkeypatch):
    package = tmp_path / "installed"
    names = ("01-first.ipynb", "02-second.ipynb")
    asset = "assets/common/views/structure.png"
    path = package / asset
    path.parent.mkdir(parents=True)
    path.write_bytes(b"image")
    payload = '{"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}'
    for name in names:
        (package / name).write_text(payload)
    catalog = [{"filename": name, "assets": [asset]} for name in names]
    (package / "index.json").write_text(json.dumps(catalog))
    monkeypatch.setattr(tutorials, "_directory", lambda: package)
    return package, names, asset


def test_linked_asset_copy_is_nested_and_deduplicated(linked_lessons, tmp_path):
    package, names, asset = linked_lessons
    destination = tmp_path / "copied"
    target = destination / asset
    target.parent.mkdir(parents=True)
    target.write_bytes(b"destination asset")
    with pytest.raises(FileExistsError):
        tutorials.copy(destination)
    assert not (destination / names[0]).exists()
    assert target.read_bytes() == b"destination asset"
    assert tutorials.copy(destination, overwrite=True) == tuple(destination / name for name in names)
    assert target.read_bytes() == (package / asset).read_bytes()


def test_linked_asset_copy_rejects_a_symlink_parent(linked_lessons, tmp_path):
    _, names, asset = linked_lessons
    destination = tmp_path / "copied"
    destination.mkdir()
    external = tmp_path / "external"
    external.mkdir()
    (destination / "assets").symlink_to(external, target_is_directory=True)
    with pytest.raises(FileExistsError):
        tutorials.copy(destination, overwrite=True)
    assert not (destination / names[0]).exists()
    assert not (external / asset.removeprefix("assets/")).exists()


@pytest.mark.parametrize("overwrite", [False, True])
def test_linked_asset_copy_rolls_back_on_publish_error(linked_lessons, tmp_path, monkeypatch, overwrite):
    _, names, asset = linked_lessons
    destination = tmp_path / "copied"
    name = "replace" if overwrite else "link"
    original = getattr(tutorials.os, name)
    case = destination / names[0]
    if overwrite:
        destination.mkdir()
        case.write_bytes(b"local edits")

    def refused(source, target, *args, **kwargs):
        if target == destination / asset:
            raise PermissionError(target)
        return original(source, target, *args, **kwargs)

    monkeypatch.setattr(tutorials.os, name, refused)
    with pytest.raises(PermissionError):
        tutorials.copy(destination, overwrite=overwrite)
    assert not (destination / names[1]).exists()
    assert not (destination / "assets").exists()
    if overwrite:
        assert case.read_bytes() == b"local edits"
    else:
        assert not case.exists()


@pytest.mark.parametrize("invalid", ["assets/../hidden", "assets//nested/x", "/assets/x", "assets/a/./x"])
def test_linked_asset_manifest_rejects_unsafe_paths(linked_lessons, invalid):
    from NRSS_XRD._notebook import lesson_assets

    source, names, _ = linked_lessons
    (source / "index.json").write_text(json.dumps([
        {"filename": names[0], "assets": [invalid]}, {"filename": names[1]},
    ]))
    with pytest.raises(ValueError, match="asset path"):
        lesson_assets(source)


def test_linked_asset_changes_only_the_fingerprints_of_its_users(tmp_path, monkeypatch):
    import runpy

    from NRSS_XRD._notebook import publication_digest

    checkout = Path(__file__).resolve().parents[1]
    file = checkout / "scripts" / "run_tutorials.py"
    if not file.exists():
        pytest.skip("requires the source runner")
    authored_inputs = runpy.run_path(str(file))["authored_inputs"]
    source = tutorials._directory()
    target = tmp_path / "data" / "tutorials"
    target.mkdir(parents=True)
    for name in ("_tutorial_style.py", "_tutorial_film.py"):
        (tmp_path / name).write_bytes(source.parents[1].joinpath(name).read_bytes())
    names = ("01-first.ipynb", "02-second.ipynb", "03-third.ipynb")
    asset = "assets/common/views/structure.png"
    (target / "index.json").write_text(json.dumps([
        {"filename": n, "assets": [asset] if i != 1 else []} for i, n in enumerate(names)
    ]))
    image = target / asset
    image.parent.mkdir(parents=True)
    image.write_bytes(b"old drawing")
    monkeypatch.setitem(authored_inputs.__globals__, "SOURCE", target)
    monkeypatch.setitem(authored_inputs.__globals__, "CHECKOUT", tmp_path)
    before = authored_inputs()
    image.write_bytes(b"new drawing")
    after = authored_inputs()
    empty = {"cells": [], "metadata": {}}
    changed = {n for n in names if publication_digest(empty, before[n]) != publication_digest(empty, after[n])}
    assert changed == {names[0], names[2]}
