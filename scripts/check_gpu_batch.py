"""Measure independent physical energy slots on one or two isolated CUDA devices."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from NRSS_XRD import DetectorPanel, layered_panel
from check_panel_scaling import setup
from cuda_allocation_trace import DeviceTrace


def worker(packet, output, slots, trace_library):
    import cupy as cp

    stack, energy, beam, region, full = setup(packet, 172)
    panel = DetectorPanel((81, 97), [145., .4, 26.], full.pitch_mm, u_hat=full.u_hat, v_hat=full.v_hat)
    energies = np.array([energy, energy-1.6, energy, energy+.6])
    options = dict(backend="cupy", recipe="compact", analyzer_basis=[0, 1, .2], ray_block=2049)
    tiny = DetectorPanel((2, 3), [145., .4, 26.], full.pitch_mm, u_hat=full.u_hat, v_hat=full.v_hat)
    layered_panel(stack, energies[:1], beam, tiny, [region], **options)
    cp.cuda.runtime.deviceSynchronize()
    with (DeviceTrace(trace_library, output.with_suffix(".trace")) if trace_library else nullcontext()) as trace:
        if trace:
            trace.mark("baseline")
        ready = perf_counter()
        dataset = layered_panel(stack, energies[slots], beam, panel, [region], **options)
        wall = perf_counter()-ready
        if trace:
            trace.mark("end")
    np.savez(output, slots=slots, energies=energies[slots], power=dataset.I_analyzed.values,
             mask=dataset.valid.values, q=dataset.q_lab_xyz.values, integral=dataset.I_pixel_solid_angle.values,
             worker_wall_s=wall, pid=os.getpid(), affinity=list(os.sched_getaffinity(0)))


def schedule(packet, root, devices, cores, trace_library=None, *, fail=False):
    root.mkdir()
    operations = []
    start = perf_counter()
    for worker_index, device in enumerate(devices):
        slots = list(range(worker_index, 4, len(devices)))
        target = root/f"worker-{worker_index}.npz"
        command = ["taskset", "-c", str(cores[worker_index]), sys.executable, __file__, str(packet), str(target),
                   "--worker", *map(str, slots)]
        if trace_library is not None:
            command.extend(["--trace-library", str(trace_library)])
        if fail and worker_index == len(devices)-1:
            command.append("--fail")
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
        operations.append((target, subprocess.Popen(command, env=environment)))
    codes = [child.wait() for _, child in operations]
    finished = perf_counter()
    if any(codes):
        return dict(exits=codes, assembly_written=False, workers_wall_s=finished-start), None
    with_arrays = []
    for target, _ in operations:
        with np.load(target) as data:
            with_arrays.append(dict(data))
    order = np.argsort(np.concatenate([data["slots"] for data in with_arrays]))
    results = {key: np.concatenate([data[key] for data in with_arrays])[order]
               for key in ("energies", "power", "mask", "q", "integral")}
    assert np.array_equal(results["power"][0], results["power"][2], equal_nan=True)
    np.savez(root/"assembled.npz", **results)
    return dict(exits=codes, assembly_written=True, workers_wall_s=finished-start,
                assembly_wall_s=perf_counter()-finished, total_wall_s=perf_counter()-start,
                process_compute_wall_s=[float(data["worker_wall_s"]) for data in with_arrays],
                affinities=[data["affinity"].tolist() for data in with_arrays],
                worker_transport_bytes=sum(target.stat().st_size for target, _ in operations)), results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--two-devices", nargs=2)
    parser.add_argument("--two-cores", nargs=2, type=int)
    parser.add_argument("--trace-library", type=Path)
    parser.add_argument("--worker", nargs="+", type=int)
    parser.add_argument("--fail", action="store_true")
    args = parser.parse_args()
    if args.worker is not None:
        if args.fail:
            return 18
        worker(args.packet, args.output, args.worker, args.trace_library)
        return 0
    if args.two_devices is None or args.two_cores is None or len(set(args.two_devices)) != 2:
        parser.error("provide two distinct devices and two CPU cores")
    args.output.mkdir()
    pairs = []
    for iteration in range(3):
        result = {}
        data = {}
        for n in ((1, 2) if iteration % 2 == 0 else (2, 1)):
            result[n], data[n] = schedule(args.packet, args.output/f"trial-{iteration}-{n}", args.two_devices[:n],
                                           args.two_cores[:n])
        for key in ("energies", "mask", "q"):
            np.testing.assert_array_equal(data[1][key], data[2][key])
        for key in ("power", "integral"):
            np.testing.assert_allclose(data[1][key], data[2][key], rtol=2e-12, atol=5e-14)
        pairs.append(result)
    peaks, _ = schedule(args.packet, args.output/"trace", args.two_devices, args.two_cores, args.trace_library)
    failure, unused = schedule(args.packet, args.output/"failure", args.two_devices, args.two_cores, fail=True)
    assert unused is None and not (args.output/"failure/assembled.npz").exists() and failure["exits"] == [0, 18]
    with (args.output/"performance.json").open("x") as stream:
        json.dump(dict(devices=args.two_devices, pairs=pairs, profiled=peaks, failure=failure,
                       shape=[81, 97], partition="independent ordered energy slots"), stream, indent=2)
        stream.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
