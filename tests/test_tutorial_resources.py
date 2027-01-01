import json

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
