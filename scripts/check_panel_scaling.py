"""Time fully assembled public layered panels with bounded CPU workers or CUDA."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
from multiprocessing import current_process, get_context
import os
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter

import numpy as np
import xarray as xr

from NRSS_XRD import Beam, DetectorPanel, FiniteDomain, ScatteringRegion, layered_panel
from check_p3ht_dwba import fixture, motif, motif_cell


PITCHES = {172: (529, 552, 289872), 75: (1213, 1266, 1529493)}
FIXTURE = None


def setup(packet, pitch):
    from scipy.spatial.transform import Rotation

    energy, crystal, optical, domain, _, stack, _, _ = fixture(packet)
    crystal, contrast, q = motif(crystal, energy, optical)
    base = Beam.grazing(1.6, "p")
    a = np.deg2rad(1.6)
    from NRSS_XRD.conventions import wavelength_A

    af = 2*np.arcsin(q*wavelength_A(energy)/(4*np.pi))-a
    theta = np.arctan2(np.cos(af)-np.cos(a), np.sin(af)+np.sin(a))-np.pi/2
    pose = Rotation.from_euler("YX", [theta-np.deg2rad(2.5), np.deg2rad(67.5)]).as_matrix()
    p = base.fields([0.])[0]
    beam = Beam(base.k_in, fields=[p, .6*p + .8j*np.cross(base.k_in, p)])
    repeat = FiniteDomain((24, 1, 1), domain.repeat_vectors_A, origin_A=-11.5*domain.repeat_vectors_A[:, 0])
    region = ScatteringRegion.from_crystal("P3HT", crystal, contrast, domain=repeat,
                                           origin_A=[0, 0, -500], rotation=pose, uniform_cell=motif_cell(crystal))
    nv, nu, _ = PITCHES[pitch]
    step = pitch/1000
    u, v = np.arange(nu), np.arange(nv)
    gap = (abs(u-(nu//2+31)) < 2)[None, :] | (((v//153) % 3 == 2) & (v % 153 == 0))[:, None]
    panel = DetectorPanel((nv, nu), (145., 0., 3.5+nv*step/2), (step, step),
                          u_hat=[0, 1, 0], v_hat=[0, 0, 1], mask=gap)
    return stack, energy, beam, region, panel


def _pin(cores):
    worker = (current_process()._identity[0]-1) % len(cores)
    os.sched_setaffinity(0, {cores[worker]})


def _tile(item):
    lo, hi, backend, block, recipe = item
    stack, energy, beam, region, full = FIXTURE
    start = perf_counter()
    panel = DetectorPanel((hi-lo, full.shape[1]), full.reference_xyz_mm, full.pitch_mm,
                          reference_pixel=full.reference_pixel-[0, lo], u_hat=full.u_hat,
                          v_hat=full.v_hat, mask=full.mask[lo:hi])
    prepared = layered_panel(stack, [energy], beam, panel, [region], recipe=recipe, ray_block=block,
                             analyzer_basis=[0, 1, .2], backend=backend, return_xarray=False)
    native_ready = perf_counter()
    result = prepared.to_xarray().assign_coords(v=np.arange(lo, hi))
    ready = perf_counter()
    return result, {"pid": os.getpid(), "affinity": sorted(os.sched_getaffinity(0)),
                    "host_high_water_bytes": getrusage(RUSAGE_SELF).ru_maxrss*1024,
                    "native_wall_s": native_ready-start, "host_copy_and_label_s": ready-native_ready}


def _assemble(outputs):
    data, times = zip(*outputs, strict=True)
    if len(data) == 1:
        return data[0], times
    corners = [ds.q_lab_corners_xyz if n == 0 else ds.q_lab_corners_xyz.isel(v_edge=slice(1, None))
               for n, ds in enumerate(data)]
    result = xr.concat([ds.drop_vars("q_lab_corners_xyz") for ds in data], dim="v",
                       data_vars="minimal", coords="minimal", compat="equals")
    result = result.assign_coords(q_lab_corners_xyz=xr.concat(corners, dim="v_edge"))
    metadata = json.loads(result.attrs["provenance_json"])
    counts = {}
    for ds in data:
        for recipe, n in json.loads(ds.attrs["provenance_json"])["executed_group_tiles"].items():
            counts[recipe] = counts.get(recipe, 0)+n
    metadata["executed_group_tiles"] = counts
    result.attrs["provenance_json"] = json.dumps(metadata)
    return result, times


def measure(packet, pitch, backend, mode, workers, block, repetitions, before=None, after=None, *, recipe="compact"):
    global FIXTURE
    FIXTURE = setup(packet, pitch)
    nv = FIXTURE[-1].shape[0]
    _, _, live = PITCHES[pitch]
    edges = np.linspace(0, nv, workers+1, dtype=int)
    tasks = [(int(lo), int(hi), backend, block, recipe) for lo, hi in zip(edges[:-1], edges[1:], strict=True)]
    timings = []

    def execution(dispatch):
        start = perf_counter()
        pieces = list(dispatch(_tile, tasks))
        received = perf_counter()
        result, tile_times = _assemble(pieces)
        duration = perf_counter()-start
        assert int(result.valid.sum()) == live and set(result.q_lab_corners_xyz.sizes.values()) >= {nv+1}
        return result, dict(wall_s=duration, receive_s=received-start, assemble_s=duration-(received-start), tiles=tile_times)

    if before:
        before()
    startup = perf_counter()
    if mode == "process":
        with ProcessPoolExecutor(workers, mp_context=get_context("fork"), initializer=_pin,
                                 initargs=(sorted(os.sched_getaffinity(0))[:workers],)) as pool:
            for _ in range(repetitions):
                result, row = execution(pool.map)
                timings.append(row)
    elif mode == "thread":
        with ThreadPoolExecutor(workers) as pool:
            for _ in range(repetitions):
                result, row = execution(pool.map)
                timings.append(row)
    else:
        for _ in range(repetitions):
            result, row = execution(map)
            timings.append(row)
    if after:
        after()
    return result, dict(timings=timings, with_worker_shutdown_s=perf_counter()-startup,
                        backend=backend, mode=mode, workers=workers, pitch_um=pitch, ray_block=block, recipe=recipe,
                        parent_affinity=sorted(os.sched_getaffinity(0)), live=live, physical_repeats=24)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--backend", choices=("numpy", "cupy"), default="numpy")
    p.add_argument("--mode", choices=("serial", "process", "thread"), default="serial")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--pitch", type=int, choices=PITCHES, required=True)
    p.add_argument("--block", type=int, default=2049)
    p.add_argument("--repetitions", type=int, default=2)
    p.add_argument("--trace", type=Path)
    p.add_argument("--recipe", choices=("compact", "compact_fused", "incident_reuse"), default="compact")
    args = p.parse_args()
    if args.workers < 1 or args.repetitions < 1 or (args.mode == "serial" and args.workers != 1):
        p.error("use positive counts and one worker for serial timing")
    if args.backend == "cupy" and args.mode != "serial":
        p.error("the CUDA workload uses one dispatching process")
    args.output.mkdir()
    params = (args.packet, args.pitch, args.backend, args.mode, args.workers, args.block, args.repetitions)
    if args.trace:
        import cupy as cp

        from cuda_allocation_trace import DeviceTrace

        # Establish the real context before tracing. Report its device footprint at baseline.
        cp.cuda.runtime.deviceSynchronize()
        with DeviceTrace(args.trace, args.output/"trace") as trace:
            stack, energy, beam, region, full = setup(args.packet, args.pitch)
            tiny = DetectorPanel((2, 3), (145., 0., 4.), full.pitch_mm, u_hat=full.u_hat, v_hat=full.v_hat)
            layered_panel(stack, [energy], beam, tiny, [region], recipe="compact", ray_block=args.block,
                          analyzer_basis=[0, 1, .2], backend="cupy")
            cp.cuda.runtime.deviceSynchronize()
            cp.get_default_memory_pool().free_all_blocks()

            def after():
                cp.cuda.runtime.deviceSynchronize()
                trace.mark("completed host result")

            result, receipt = measure(*params, before=lambda: trace.mark("baseline"), after=after, recipe=args.recipe)
    else:
        result, receipt = measure(*params, recipe=args.recipe)
    valid = result.valid.values[0]
    omega = result.solid_angle_sr.values[valid]
    channels = result.I_analyzed.values[0, valid]
    receipt["integrated_analyzed"] = np.einsum("r,rcj->cj", omega, channels).tolist()
    receipt["parent_high_water_bytes"] = getrusage(RUSAGE_SELF).ru_maxrss*1024
    (args.output/"summary.json").write_text(json.dumps(receipt, indent=2)+"\n")
    np.savez(args.output/"aperture.npz", valid=valid, omega=omega, power=channels,
             centers=result.q_lab_xyz.values, corners=result.q_lab_corners_xyz.values,
             integral=result.I_pixel_solid_angle.values)
    print(args.pitch, args.backend, args.mode, args.workers, [s["wall_s"] for s in receipt["timings"]], flush=True)


if __name__ == "__main__":
    main()
