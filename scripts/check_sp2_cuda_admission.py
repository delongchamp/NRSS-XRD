"""Exercise CUDA admission and a real allocation failure on an exact installed wheel."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("scripts",type=Path)
parser.add_argument("output",type=Path)
parser.add_argument("--device",required=True)
parser.add_argument("--commit",required=True)
args=parser.parse_args()
sys.path.insert(0,str(args.scripts))
from cuda_budget_device import compute_residency, device_memory, make_budget

before=compute_residency(args.device)
assert not before, "resource probe requires an isolated GPU"
initial=device_memory(args.device)
budget=make_budget(args.device,512*2**20,version=2)

import cupy as cp
import numpy as np
from NRSS_XRD import CoherenceDomain
from NRSS_XRD.backends import resolve_backend
from NRSS_XRD.cuda_memory import cuda_allocation_failure, cuda_budget_eligible, validate_cuda_tuning, working_space
from NRSS_XRD.qualification import installed_wheel_digest
from NRSS_XRD.sp2_dispatch import workflow_call

start=perf_counter()
medium=resolve_backend("cupy")
bridge=cp.cuda.runtime
free,capacity=bridge.memGetInfo()
threshold=8*2**20
ceiling=128*2**20
tuning={"trial_workspace_bytes":ceiling}
envelope=dict(family="CBOX",budget=budget,required_free_bytes=threshold,peak_bytes=64*2**20,tuning=tuning)
actual={}
for available in (threshold-1,threshold,threshold+1):
    with patch.object(bridge,"memGetInfo",return_value=(available,capacity)) as synthetic:
        actual[str(available)] = cuda_budget_eligible(envelope,medium,family="CBOX",ceilings=tuning)
        assert synthetic.call_count==1
assert list(actual.values())==[False,True,True]
assert not cuda_budget_eligible(envelope,medium,family="CDWB")
assert not cuda_budget_eligible(envelope,medium,family="CBOX",ceilings={"trial_workspace_bytes":ceiling-1})
with patch.object(bridge,"memGetInfo",side_effect=OSError("deliberately unavailable telemetry")):
    assert not cuda_budget_eligible(envelope,medium,family="CBOX",ceilings=tuning)
hardware=bridge.getDeviceProperties(medium.device)
with patch.object(bridge,"getDeviceProperties",return_value=hardware|{"uuid":bytes(16)}):
    assert not cuda_budget_eligible(envelope,medium,family="CBOX",ceilings=tuning)
try:
    validate_cuda_tuning("CBOX",{"ray_block":1},budget["budget_bytes"])
except ValueError as error:
    invalid_tuning=str(error)
else:
    raise AssertionError("unexpected tuning was accepted")

open_limit,_=working_space(medium,budget["budget_bytes"],budget=budget)
device_start=bridge.memGetInfo()[0]
allocation=cp.cuda.Memory(64*2**20)
device_pressure=bridge.memGetInfo()[0]
pressured_limit,reason=working_space(medium,budget["budget_bytes"],budget=budget)
assert device_start-device_pressure >= 64*2**20
assert open_limit-pressured_limit >= 64*2**20 and reason=="remaining device budget"
del allocation
recovered=bridge.memGetInfo()[0]
assert recovered>=device_start

cell=np.diag([3.4,2.1,1.4])
sites=np.array([[.2,.1,.1],[.37,.41,.65]])
q=np.array([[-.51,.19,.17],[.51,-.19,-.17]])
domain=CoherenceDomain((.43,.2,.14))
inputs=(cell,sites,q,[1.+.2j,-.7+.3j])
recipe="box_pair"
def run(mode):
    return medium.to_host(domain.born(*inputs,backend="cupy",method=mode).per_window)
reference=run(recipe)
pool=cp.get_default_memory_pool()
pool.free_all_blocks()
prior_limit=pool.get_limit()
lim=8*2**20
fallback_steps=[]
def execute(method):
    fallback_steps.append(method)
    if method=="box_fast":
        cp.empty(16*2**20,np.uint8)
        raise AssertionError("allocation was expected to fail on the actual memory pool")
    return run(method)
def test_only_selection(*_arguments,tuning,**_options):
    tuning.update({"trial_workspace_bytes":ceiling})
    return "box_fast"
try:
    pool.set_limit(size=lim)
    with patch("NRSS_XRD.sp2_dispatch.read_workflow_recipe",side_effect=test_only_selection):
        observed=workflow_call("CBOX",medium,ceiling,lambda:{"isolated_test":True},"auto",args.output,execute)
        np.testing.assert_allclose(observed,reference,atol=1e-12,rtol=1e-11)
        assert fallback_steps==["box_fast","box_pair"]
        expected=RuntimeError("deliberate nonallocation failure")
        def failure(_method):
            raise expected
        try:
            workflow_call("CBOX",medium,ceiling,lambda:{"isolated_test":True},"auto",args.output,failure)
        except RuntimeError as received:
            assert received is expected
        else:
            raise AssertionError("unrelated error was swallowed")
    try:
        cp.empty(16*2**20,np.uint8)
    except cp.cuda.memory.OutOfMemoryError as error:
        assert cuda_allocation_failure(medium,error)
        failure_message=str(error)
    else:
        raise AssertionError("constrained pool allocation succeeded")
finally:
    pool.set_limit(size=prior_limit)
    pool.free_all_blocks()
    medium.synchronize()
end=device_memory(args.device)
with args.output.open("x") as stream:
    json.dump(dict(
        wheel_sha256=installed_wheel_digest(),commit=args.commit, initial_NVML=initial, final_NVML=end,
        budget=budget, CUDA_capacity=capacity, initial_CUDA_free=free,
        initial_residency=before, observed_edge=actual,
        rejected_wrong_family_and_device=True,rejected_unavailable_telemetry=True,rejected_wrong_ceiling=True,
        invalid_tuning=invalid_tuning, real_pressure=dict(bytes=64*2**20,before=device_start,under=device_pressure,
            restored=recovered,before_workspace=open_limit,under_workspace=pressured_limit),
        real_allocation=dict(limit=lim,requested=16*2**20,message=failure_message),
        fallback=dict(simulated_selection="disposable resolver test seam",production_dispatch=True,
            routes=fallback_steps,absolute_error=float(abs(observed-reference).max()),
            unrelated_propagated=str(expected)), wall_s=perf_counter()-start),stream,indent=2,allow_nan=False)
    stream.write("\n")
