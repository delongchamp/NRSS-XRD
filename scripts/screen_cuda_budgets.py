"""Screen eligible CUDA workflows over independent device-workspace ranges."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from cuda_allocation_trace import DeviceTrace
from cuda_budget_device import compute_residency, device_memory, make_budget, trace_charge
from qualification_cases import comparison, screen
from qualify_cv import host_peak_rss


def write(path, value):
    def json_value(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(f"Cannot encode {type(value).__name__} in {path}")

    with path.open("x") as stream:
        json.dump(value,stream,indent=2,allow_nan=False,default=json_value)
        stream.write("\n")


def archive_detector_response(report, output):
    for arm, (_, diagnostic) in enumerate(report["observed"]):
        if not isinstance(diagnostic, dict) or "response" not in diagnostic:
            continue
        receipts = []
        for label, dataset in zip(("detector", "reduction"), diagnostic["response"], strict=True):
            filename = output/f"{label}-arm-{arm}.npz"
            arrays = {}
            for name, variable in dataset.variables.items():
                values = np.asarray(variable)
                if values.dtype.hasobject:
                    if not all(isinstance(value, str) for value in values.flat):
                        raise TypeError(f"Invalid detector coordinate dtype for {name}")
                    values = values.astype(str)
                arrays[name] = values
            with filename.open("xb") as stream:
                np.savez_compressed(stream, **arrays)
            with filename.open("rb") as stream:
                digest = file_digest(stream, "sha256").hexdigest()
            receipts.append(dict(archive=filename.name, sha256=digest, schema=dataset.to_dict(data=False)))
        diagnostic["response"] = receipts


def probe(args):
    initial = device_memory(args.uuid)
    processes = compute_residency(args.uuid)
    tuning = dict(ray_block=args.rays,trial_workspace_bytes=args.workspace) if args.rays is not None else {}
    sample = comparison(args.family, "cupy", args.packet, args.guard, cuda_tuning=tuning, hardening=args.hardening)
    args.output.mkdir()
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
        after = compute_residency(args.uuid)
        if any(after.get(pid) != value for pid, value in processes.items()) or len(after.keys()-processes.keys()) != 1:
            raise ValueError("CUDA residency changed during the screen")
        peak.update(trace_charge(received,initial,final))
        peak["compute_residency"] = [processes, after]
    except ValueError as error:
        peak["unverified"] = str(error)
    observed, arrays = screen(sample,"cupy",3)
    np.savez_compressed(args.output/"arrays.npz", **arrays)
    archive_detector_response(observed, args.output)
    write(args.output/"screen.json",dict(tuning=tuning,arm=arm,peak=peak,screen=observed))


def sweep(args):
    args.output.mkdir()
    budget = make_budget(args.uuid,args.budget_bytes,version=2)
    write(args.output/"initial-device-budget.json",budget)
    mib = 2**20
    workspaces = [size*mib for size in (256,512,1024,2048,4096,8192,16384,32768) if size*mib < budget["budget_bytes"]]
    workspaces.append(budget["budget_bytes"])
    cases = [(256,256*mib,0,0)]
    cases += [(rays,workspaces[0],0,1) for rays in (256,512,1024,2048,4096,8192,16384,22869)]
    cases += [(22869,capacity,0,1) for capacity in workspaces[1:]]
    if args.family not in ("I", "W"):
        cases = [(None, None, guard, arm) for guard in range(3) for arm in range(2)]
    rows = []

    def run(rays,capacity,guard,arm):
        directory = args.output/f"sample-{len(rows):02d}"
        command = [sys.executable, "-B", str(Path(__file__).resolve()), str(args.packet), str(directory),
                   "--uuid", args.uuid, "--trace", str(args.trace), "--family", args.family, "--probe",
                   "--guard", str(guard), "--arm", str(arm)]
        if rays is not None:
            command.extend(("--rays", str(rays), "--workspace", str(capacity)))
        if args.hardening is not None:
            command.extend(("--hardening", str(args.hardening)))
        completed = subprocess.run(command, capture_output=True, text=True)
        if not directory.exists():
            directory.mkdir()
        (directory/"stdout.log").write_text(completed.stdout)
        (directory/"stderr.log").write_text(completed.stderr)
        if completed.returncode:
            rows.append(dict(guard=guard, arm_index=arm, tuning={} if rays is None else
                             dict(ray_block=rays, trial_workspace_bytes=capacity), error=completed.returncode,
                             source=str(directory)))
            print(args.family, guard, arm, rows[-1]["tuning"], "failed", flush=True)
            return
        screen = json.loads((directory/"screen.json").read_text())
        row = dict(guard=guard,arm_index=arm,**screen,source=str(directory))
        rows.append(row)
        print(guard,screen["arm"],screen["tuning"],screen["screen"]["median_wall_ms"],
              screen["peak"].get("cuda_total",screen["peak"].get("unverified")),flush=True)

    for point in cases:
        run(*point)
    def eligible(row):
        if "peak" not in row:
            return False
        p = row["peak"]
        return (0 < p["cuda_live"] <= p["cuda_reserved"] <= p.get("cuda_total", -1) <= budget["budget_bytes"]
                and p["host_rss"] <= 2*2**30 and row["screen"]["eligibility_arms_executed"])

    viable = [row for row in rows if row["arm_index"] == 1 and row["guard"] == 0 and eligible(row)]
    def cost(row):
        return row["screen"]["median_wall_ms"][1], row["peak"]["cuda_total"]
    frontier = sorted((row for row in viable if not any(
        all(a<=b for a,b in zip(cost(other),cost(row),strict=True)) and cost(other)!=cost(row) for other in viable
    )),key=lambda row: (*cost(row),row["tuning"].get("trial_workspace_bytes", 0)))
    fastest = cost(frontier[0])[0] if frontier else None
    finalists = sorted((row for row in frontier if cost(row)[0] <= 1.03*fastest
                        and row["screen"]["median_wall_ms"][0]/cost(row)[0] >= 1.05),
                       key=lambda row: (cost(row)[1], cost(row)[0], row["tuning"].get("trial_workspace_bytes", 0)))
    selected = None
    for finalist in finalists:
        tuning = finalist["tuning"]
        if args.family in ("I", "W"):
            start = len(rows)
            for guard in (1, 2):
                run(tuning["ray_block"], tuning["trial_workspace_bytes"], guard, 1)
            if not all(eligible(row) for row in rows[start:]):
                continue
        selected = tuning
        break
    write(args.output/"frontier.json",dict(family=args.family, budget=budget, rows=rows, frontier=frontier,
                                         selected=selected, candidate_arm=None if not frontier else frontier[0]["arm"],
                                         selection_rule="lowest measured total within 3% of fastest, at least 1.05 times faster than incumbent, all roles within budget"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--uuid",required=True)
    p.add_argument("--trace",required=True,type=Path)
    p.add_argument("--budget-bytes",type=int)
    p.add_argument("--family",default="I",choices=("H","R","W","I","O1","O2","O3"))
    p.add_argument("--hardening",type=Path)
    p.add_argument("--probe",action="store_true")
    p.add_argument("--rays",type=int)
    p.add_argument("--workspace",type=int)
    p.add_argument("--guard",type=int,choices=(0,1,2))
    p.add_argument("--arm",type=int,choices=(0,1))
    args = p.parse_args()
    (probe if args.probe else sweep)(args)
