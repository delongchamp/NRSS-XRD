"""Race persistent CPU workers and CUDA streams on disjoint strip tiles."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import nullcontext
from hashlib import file_digest
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from NRSS_XRD import OOPRule
from NRSS_XRD.backends import get_backend_info, resolve_backend
from NRSS_XRD.qualification import installed_wheel_digest, package_code_digest
from check_ac_strips import depth_mixture, experiment, inputs
from configure_sp2_campaign import physical_core
from cuda_allocation_trace import DeviceTrace
from qualify_cv import host_peak_rss


def setup(physical, rays, rule, backend, cores):
    global STATE
    STATE = physical, rays, rule, backend
    if cores:
        from multiprocessing import current_process
        worker = current_process()._identity[-1]
        os.sched_setaffinity(0, {cores[(worker-1)%len(cores)]})


def solve(item):
    physical, rays, rule, backend = STATE
    numbers, stream = item
    medium = resolve_backend(backend)
    with stream if stream is not None else nullcontext():
        events = None if stream is None else (medium.xp.cuda.Event(), medium.xp.cuda.Event())
        if events:
            events[0].record()
        begin = perf_counter()
        power, details = depth_mixture(physical, rays[numbers], rule, backend, 1, 1, method="joint_strip")
        if events:
            events[1].record()
        medium.synchronize()
        wall = perf_counter()-begin
        device = None if events is None else medium.xp.cuda.get_elapsed_time(*events)
    return (power, dict(tile=numbers.tolist(), elapsed_seconds=wall, device_ms=device, pid=os.getpid(),
                        peak_rss_bytes=host_peak_rss(), affinity=sorted(os.sched_getaffinity(0)),
                        pose_evaluations=details["ray_pose_evaluations"], executed=details["executed"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--backend",required=True,choices=("numpy","cupy"))
    parser.add_argument("--cores",type=int,nargs="+",required=True)
    parser.add_argument("--trace-library",type=Path)
    args = parser.parse_args()
    cores = args.cores
    cuda = args.backend == "cupy"
    if (len(cores) != (1 if cuda else 24) or len({physical_core(cpu) for cpu in cores}) != len(cores)
            or (cuda and args.trace_library is None)):
        parser.error("supply distinct physical cores and the trace library for CUDA")
    os.sched_setaffinity(0, set(cores))
    medium = resolve_backend(args.backend)
    model = experiment(args.data,.075,1)
    pole_block, workspace = 32, 192*2**20
    physical = inputs(model,pole_block,workspace)
    directions = model["rays"][np.linspace(9,len(model["rays"])-17,79).round().astype(int)]
    tiles = [np.arange(i,min(i+3,len(directions))) for i in range(0,len(directions),3)]
    rule = OOPRule.solid_angle(46.3,6,11,35,gamma_shift=.229,spin_shift=.419)
    args.output.mkdir(parents=True,exist_ok=True)
    rows = []
    result_path = args.output/f"WF-{args.backend}.json"
    result = dict(id="WF",backend=args.backend,device=get_backend_info(args.backend),
                  code_sha256=package_code_digest(),wheel_sha256=installed_wheel_digest(),
                  cores=cores,work=dict(shape=[len(tiles),len(directions)],pole_block=pole_block,
                  workspace_bytes_each=workspace, poles=len(rule.poles), spins=len(rule.spin_rad)),
                  rows=rows,nominees=[])
    config = (("stream", 1),("stream",2),("stream",4)) if cuda else tuple(
        (kind,count) for kind in ("process","thread") for count in (1,4,24))
    expected = None
    for kind,count in config:
        label = f"{kind}-{count}"
        os.sched_setaffinity(0,set(cores[:count]))
        streams = [medium.xp.cuda.Stream(non_blocking=True) for _ in range(count)] if cuda else [None]*count
        requests = list(zip(tiles,(streams[i%count] for i in range(len(tiles))),strict=True))
        setup(physical,directions,rule,args.backend,None)
        pool_type = ProcessPoolExecutor if kind == "process" else ThreadPoolExecutor
        start = perf_counter()
        affinity = cores[:count] if kind == "process" else None
        with pool_type(count,initializer=setup,initargs=(physical,directions,rule,args.backend,affinity)) as pool:
            setup_wall = perf_counter()-start

            def run():
                before = perf_counter()
                observed = list(pool.map(solve,requests))
                elapsed = perf_counter()-before
                output = np.concatenate([power for power,_ in observed])
                details = [row for _,row in observed]
                by_worker = {row["pid"]:row["peak_rss_bytes"] for row in details}
                return output,dict(wall_seconds=elapsed,tiles=details,
                    summed_worker_peak_upper_bound_bytes=sum(by_worker.values()),
                    parent_peak_rss_bytes=host_peak_rss())

            raw = []
            for i in range(-2,6):
                output, receipt = run()
                if expected is None:
                    expected = output
                signed = output-expected
                np.testing.assert_allclose(output,expected,rtol=1e-10,atol=1e-12)
                if i >= 0:
                    raw.append(receipt | dict(index=i,
                        max_absolute_e2=float(abs(signed).max()),
                        relative_l2=float(np.linalg.norm(signed)/np.linalg.norm(expected))))
            trace = None
            if cuda:
                medium.xp.get_default_memory_pool().free_all_blocks()
                destination = args.output/label
                with DeviceTrace(args.trace_library,destination) as capture:
                    capture.mark("baseline")
                    run()
                    capture.mark("completed")
                report = destination/"peaks.json"
                trace = json.loads(report.read_bytes())
                trace = {key:trace[key] for key in ("measured_absolute_cuda_total_bytes",
                         "cupy_live_peak_bytes","pool_reserved_driver_peak_bytes","trace_complete_at_markers")}
                with report.open("rb") as file:
                    trace.update(path=str(report),sha256=file_digest(file,"sha256").hexdigest())
        seconds = float(np.median([row["wall_seconds"] for row in raw]))
        rows.append(dict(configuration=label,warmups=2,pool_setup_seconds=setup_wall,runs=raw,
                         median_seconds=seconds,cuda_trace=trace,science_passed=True))
        temporary = result_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        temporary.replace(result_path)
        print(label,seconds,flush=True)


if __name__ == "__main__":
    main()
