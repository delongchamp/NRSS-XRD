import json

import pytest

from NRSS_XRD import tutorials


def test_tutorials_packaged_copy_and_replace(tmp_path):
    files = tutorials.copy(tmp_path)
    assert len(files) == 16 and tuple(path.name for path in files) == tutorials.list()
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
