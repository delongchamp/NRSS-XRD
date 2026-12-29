"""Prepare the private SP2 qualifier inputs from the complete required board."""

import argparse
from functools import cache
import json
import os
from pathlib import Path


def write_once(path, value):
    if path.exists():
        if json.loads(path.read_bytes()) != value:
            raise ValueError(f"existing immutable campaign input differs: {path}")
        return
    with path.open("x") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


@cache
def cpuinfo():
    rows = {}
    for block in Path("/proc/cpuinfo").read_text().split("\n\n"):
        fields = dict(tuple(part.strip() for part in line.split(":", 1)) for line in block.splitlines() if ":" in line)
        if {"processor", "physical id", "core id"} <= fields.keys():
            rows[int(fields["processor"])] = fields["physical id"], fields["core id"]
    return rows


def physical_core(cpu):
    topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
    try:
        return tuple((topology/name).read_text().strip() for name in ("physical_package_id", "core_id"))
    except FileNotFoundError:
        return cpuinfo()[cpu]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sp2", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--science", required=True, type=Path)
    parser.add_argument("--tracer", required=True, type=Path)
    parser.add_argument("--cpu-cores", type=int, nargs="+", required=True)
    parser.add_argument("--cuda", nargs=2, metavar=("UUID", "CPU"), action="append", required=True)
    parser.add_argument("--pole-widths", nargs=2, type=int, metavar=("CONTROL", "TRIAL"))
    parser.add_argument("--cuda-pole-widths", nargs=2, type=int, metavar=("CONTROL", "TRIAL"))
    parser.add_argument("--tuning", nargs=2, type=str, metavar=("RACE", "SCREEN_JSON"), action="append", default=[])
    args = parser.parse_args()

    board = args.sp2/"plans/required.json"
    points = json.loads(board.read_bytes())
    counts = {backend: sum(row["backend"] == backend for row in points.values()) for backend in ("numpy", "cupy")}
    if counts != {"numpy": 15, "cupy": 18} or sum(row["compact_guard"] for row in points.values()) != 4:
        raise ValueError("the SP2 input must declare all 33 points and four guards")
    if len(args.cpu_cores) > counts["numpy"] or len(args.cuda) > counts["cupy"]:
        raise ValueError("give at most one worker per point")
    cpus = [*args.cpu_cores, *(int(cpu) for _, cpu in args.cuda)]
    if not set(cpus) <= os.sched_getaffinity(0) or len({physical_core(cpu) for cpu in cpus}) != len(cpus):
        raise ValueError("the workers require available and distinct physical CPU cores")
    if len({device for device, _ in args.cuda}) != len(args.cuda):
        raise ValueError("CUDA workers require distinct devices")
    tunings = dict(args.tuning)
    if len(tunings) != len(args.tuning) or not tunings.keys() <= points.keys():
        raise ValueError("give one measured tuning file for an existing point")
    wheel, = (args.build/"dist").glob("*.whl")
    root = args.output.resolve().parent
    contenders = root/"sp2-contenders"
    contenders.mkdir(parents=True, exist_ok=True)
    shards = {}
    for backend, devices in (("numpy", [(None, cpu) for cpu in args.cpu_cores]), ("cupy", args.cuda)):
        rows = [(name, row) for name, row in points.items() if row["backend"] == backend]
        for index, (device, cpu) in enumerate(devices):
            name = f"sp2-{backend}-{index:02d}"
            shard = dict(backend=backend, cpu=int(cpu), interpreter=str(args.build/f"venv-{backend}/bin/python"),
                         manifest=str(root/name/"manifest.json"), contenders=[])
            if device is not None:
                shard.update(device=device, cupy_cache=str(root/name/"kernel-cache"))
            shards[name] = shard
            for label, row in rows[index::len(devices)]:
                family = row["family"]
                match = dict(family=family, nominee=label)
                if row["variant"] is not None:
                    match["variant"] = row["variant"]
                widths = args.pole_widths if backend == "numpy" else args.cuda_pole_widths
                if family == "O1" and widths is not None:
                    match["pole_widths"] = widths
                if label in tunings:
                    match["tuning_screen"] = str(Path(tunings[label]).resolve(strict=True))
                matches = [match]
                if row["compact_guard"]:
                    matches.append(dict(match, nominee=label+"-compact", compact_guard_for=label))
                for contender in matches:
                    path = contenders/(contender["nominee"]+".json")
                    write_once(path, contender)
                    shard["contenders"].append(str(path))

    hardening = args.sp2/"reference/ac/reference/previous"
    config = dict(mandatory=str(board), release_science=str(args.science), wheel=str(wheel),
                  source=str(args.source), packet=str(args.data), hardening=str(hardening),
                  fc=str(hardening/"reference/rc/reference/fc"), sp2=str(args.sp2),
                  trace_library=str(args.tracer), index=str(root/"sp2-index.json"), shards=list(shards.values()))
    write_once(args.output, config)


if __name__ == "__main__":
    main()
