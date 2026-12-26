"""Screen exact pixel batches over the useful ray and device-workspace ranges."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from cuda_allocation_trace import DeviceTrace
from cuda_budget_device import device_memory, make_budget, trace_charge
from qualification_cases import comparison, screen
from qualify_cv import host_peak_rss


def write(path, value):
    with path.open("x") as stream:
        json.dump(value,stream,indent=2,allow_nan=False)
        stream.write("\n")


def probe(args):
    import numpy as np

    initial = device_memory(args.uuid)
    tuning = dict(ray_block=args.rays,trial_workspace_bytes=args.workspace)
    sample = comparison("I","cupy",args.packet,args.guard,cuda_tuning=tuning)
    args.output.mkdir()
    observed, arrays = screen(sample,"cupy",3)
    np.savez_compressed(args.output/"arrays.npz", **arrays)
    from cupy import get_default_memory_pool
    get_default_memory_pool().free_all_blocks()
    arm = sample.names[args.arm]
    with DeviceTrace(args.trace, args.output/"peak") as trace:
        trace.mark("baseline")
        for _ in range(3):
            _,actual,_ = sample.run(arm)
            assert actual == arm
        trace.mark("completed")
    final = device_memory(args.uuid)
    received = json.loads((args.output/"peak/peaks.json").read_text())
    peak = dict(cuda_live=received["cupy_live_peak_bytes"],cuda_reserved=received["pool_reserved_driver_peak_bytes"],
                host_rss=host_peak_rss())
    try:
        peak.update(trace_charge(received,initial,final))
    except ValueError as error:
        peak["unverified"] = str(error)
    write(args.output/"screen.json",dict(tuning=tuning,arm=arm,peak=peak,screen=observed))


def sweep(args):
    args.output.mkdir()
    budget = make_budget(args.uuid,args.budget_bytes)
    write(args.output/"initial-device-budget.json",budget)
    mib = 2**20
    workspaces = [size*mib for size in (256,512,1024,2048,4096,8192,16384,32768) if size*mib < budget["budget_bytes"]]
    workspaces.append(budget["budget_bytes"])
    cases = [(256,256*mib,0,0)]
    cases += [(rays,workspaces[0],0,1) for rays in (256,512,1024,2048,4096,8192,16384,22869)]
    cases += [(22869,capacity,0,1) for capacity in workspaces[1:]]
    rows = []

    def run(rays,capacity,guard,arm):
        directory = args.output/f"sample-{len(rows):02d}"
        subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),str(args.packet),str(directory),
                        "--uuid",args.uuid,"--trace",str(args.trace),"--probe",
                        "--rays",str(rays),"--workspace",str(capacity),"--guard",str(guard),"--arm",str(arm)],check=True)
        screen = json.loads((directory/"screen.json").read_text())
        row = dict(guard=guard,**screen,source=str(directory))
        rows.append(row)
        print(guard,screen["arm"],screen["tuning"],screen["screen"]["median_wall_ms"],
              screen["peak"].get("cuda_total",screen["peak"].get("unverified")),flush=True)

    for point in cases:
        run(*point)
    viable = [row for row in rows[1:] if row["peak"].get("cuda_total",budget["budget_bytes"]+1) <= budget["budget_bytes"]
              and row["screen"]["eligibility_arms_executed"]]
    def cost(row):
        return row["screen"]["median_wall_ms"][1], row["peak"]["cuda_total"]
    frontier = sorted((row for row in viable if not any(
        all(a<=b for a,b in zip(cost(other),cost(row),strict=True)) and cost(other)!=cost(row) for other in viable
    )),key=lambda row: (*cost(row),row["tuning"]["trial_workspace_bytes"]))
    if not frontier:
        raise ValueError("No batch in the measured sweep has qualified peak evidence")
    selected = frontier[0]["tuning"]
    for guard in (1,2):
        run(selected["ray_block"],selected["trial_workspace_bytes"],guard,1)
    write(args.output/"frontier.json",dict(budget=budget,rows=rows,frontier=frontier,selected=selected))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--uuid",required=True)
    p.add_argument("--trace",required=True,type=Path)
    p.add_argument("--budget-bytes",type=int)
    p.add_argument("--probe",action="store_true")
    p.add_argument("--rays",type=int)
    p.add_argument("--workspace",type=int)
    p.add_argument("--guard",type=int,choices=(0,1,2))
    p.add_argument("--arm",type=int,choices=(0,1))
    args = p.parse_args()
    (probe if args.probe else sweep)(args)
