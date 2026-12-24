import json

import pytest

from NRSS_XRD import tutorials


def test_tutorials_packaged_copy_and_replace(tmp_path):
    files = tutorials.copy(tmp_path)
    assert len(files) == 11 and tuple(path.name for path in files) == tutorials.list()
    for i, path in enumerate(files):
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
