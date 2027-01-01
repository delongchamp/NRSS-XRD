"""Check that an interrupted application run can reopen only the same energy."""

from pathlib import Path
from runpy import run_path

import numpy as np
import pytest


def test_sp2_signed_checkpoint_binding(tmp_path, monkeypatch):
    scripts=Path(__file__).resolve().parents[1]/"scripts"
    monkeypatch.syspath_prepend(str(scripts))
    driver=run_path(str(scripts/"check_sp2_window_application.py"))
    encode, decode = (driver[name] for name in ("archive_energy","read_energy"))
    path=tmp_path/"energy-0.npz"
    proof=dict(request_sha256="1"*64,energy_index=0,energy_eV=2476.)
    powers=np.arange(36,dtype=np.float64).reshape(1,3,2,2,3)
    arrays=dict(box_raw=powers,box_cell=powers/2,box_mean=np.zeros((1,3,2,2,2),np.complex128),
                box_n=np.asarray(2.))
    encode(path,proof | {"models":{"box":{"seconds":1.}}},arrays)
    assert not path.with_suffix(".json").exists()
    models=[("box",None,None)]
    restored=decode(path,proof,models,2,1)
    np.testing.assert_array_equal(restored["box"][0],powers)
    with pytest.raises(ValueError,match="changed energy"):
        decode(path,dict(proof,energy_index=1),models,2,1)
    path.with_suffix(".json").write_text("{}")
    with pytest.raises(ValueError,match="checksum"):
        decode(path,proof,models,2,1)
