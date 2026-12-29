"""Verify that CUDA eligibility readbacks audit signed paths on both routes."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


def test_cuda_fallback_eligibility_audits_signed_paths(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from qualify_finite_workflows import audit, verify_cuda_fallback

    memory = SimpleNamespace(memGetInfo=lambda: (32,64), getDeviceProperties=lambda _: {"uuid":bytes(range(16))})
    runtime = SimpleNamespace(cuda=SimpleNamespace(runtime=memory,Device=lambda: SimpleNamespace(id=0)),
                              get_default_memory_pool=lambda: None)
    monkeypatch.setitem(sys.modules,"cupy",runtime)
    registry=tmp_path/"active.json"
    registry.write_text(json.dumps({"active":{"point":{"proof":"checked"}}}))
    before=registry.read_bytes()
    (tmp_path/"proof-checked.json").write_text(json.dumps({"cuda_memory":{"required_free_bytes":16}}))
    jones=np.full((3,2,2),1.+2j)
    powers=abs(jones)**2
    paths=np.full((3,2,2,2,2),.25+.5j)
    controls={"J_sp_mean":jones,"signed_paths":paths}
    wrong=paths.copy()
    wrong[-1,-1,-1,-1,-1]*=-1
    incumbent=(powers,"dense_reference",controls)
    observations=[]
    corrupt=False

    def automatic(_registry):
        try:
            available=memory.memGetInfo()[0]>=16 and any(memory.getDeviceProperties(0)["uuid"])
        except OSError:
            available=False
        if available:
            return powers,"sparse_harmonics",controls | {"signed_paths":wrong if corrupt else paths}
        return incumbent

    def science_check(out):
        observations.append(out[1])

    compare=SimpleNamespace(automatic=automatic,names=("dense_reference","sparse_harmonics"),
                            science_check=science_check)
    plan=dict(scope="point",family="SPARSE",harmonic=False)
    axes=("ray","analyzer","incident")
    expected,_=audit(incumbent,powers,jones,harmonic=False,power_axes=axes,signed_paths=paths)
    limits=dict.fromkeys(expected,1e-11)
    result=verify_cuda_fallback(compare,registry,plan,incumbent,powers,jones,limits,None,
                               power_axes=axes,paths=paths)["cuda_fallback"]
    assert result["at_and_above_routes"]==["sparse_harmonics","sparse_harmonics"]
    assert result["ineligible_route"]==result["wrong_device_route"]=="dense_reference"
    assert result["scientific_readbacks"]["eligible_16"]["errors"]["amplitude_scaled"]==0.
    assert observations[:2]==["sparse_harmonics","sparse_harmonics"]
    assert result["registry_bytes_preserved"] and registry.read_bytes()==before

    corrupt=True
    with pytest.raises(ValueError,match="automatic replay exceeded the numerical gates"):
        verify_cuda_fallback(compare,registry,plan,incumbent,powers,jones,limits,None,
                             power_axes=axes,paths=paths)
