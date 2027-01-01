"""Screen double-precision CUDA phase contractions on real film path inputs."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from NRSS_XRD import LayeredScattering
from check_panel_scaling import setup


from NRSS_XRD._cuda_phase import SOURCE



def clock(cp, fn):
    stream = cp.cuda.get_current_stream()
    stream.synchronize()
    event, end = cp.cuda.Event(), cp.cuda.Event()
    start = perf_counter()
    event.record()
    result = fn()
    end.record()
    end.synchronize()
    return result, [(perf_counter()-start)*1000, cp.cuda.get_elapsed_time(event, end)]


def inputs(packet, n, limit):
    import cupy as cp

    stack, energy, beam, region, panel = setup(packet, 172)
    directions = panel.geometry(beam, [energy]).k_out_unit.values.reshape(-1, 3)
    ids = np.linspace(0, len(directions)-1, n, dtype=int)
    rays = np.ascontiguousarray(directions[ids])
    plan = LayeredScattering(stack, energy, beam.k_in, rays, backend="cupy", recipe="compact")
    pos, _, _ = region._geometry()
    pos = pos[:limit]
    depths = -pos[:, 2]
    fields = plan._incident_fields(region.layer, depths, paths=True)
    tensor = cp.asarray(region._contrast[:limit]*region._occupancy[:limit, None, None])
    src = cp.einsum("sqp,savp->savq", tensor, fields).reshape(len(pos), 12)
    kz = plan._modes_rev[0].depth_wave_number_Ainv[:, 1]
    arrays = tuple(cp.ascontiguousarray(cp.asarray(x)) for x in (plan.q_lab_Ainv[:, :2], pos[:, :2], kz, depths, src))
    assert len(pos) == limit
    return plan, region, arrays


def screen(cp, packet, output):
    compiled = cp.RawModule(code=SOURCE, options=("--std=c++11",))
    start = perf_counter()
    contract, phases = (compiled.get_function(x) for x in ("contract", "phases"))
    compile_ms = (perf_counter()-start)*1000
    rows = []
    for ray_count, limit in ((33, 612), (257, 612), (2049, 612), (2049, 255), (2049, 102), (0, 612)):
        plan, region, array = inputs(packet, max(1, ray_count), limit)
        rays, pos, kz, depth, sources = array
        rays, kz = rays[:ray_count], kz[:ray_count]
        result = cp.empty((ray_count, 12), dtype=cp.complex128)
        matrix = cp.empty((ray_count, limit), dtype=cp.complex128)

        def ordinary():
            return (cp.exp(-1j*(rays@pos.T))*cp.exp(1j*kz[:, None]*depth[None, :])) @ sources

        def fused(threads):
            if ray_count:
                contract((ray_count,), (threads,), (rays, pos, kz, depth, sources, np.int32(limit), result),
                         shared_mem=16*threads)
            return result

        def corrected():
            if ray_count:
                phases(((ray_count*limit+127)//128,), (128,),
                       (rays, pos, kz, depth, np.int32(ray_count), np.int32(limit), matrix))
            return matrix @ sources

        methods = {"cupy": ordinary, "phase_then_blas": corrected}
        methods.update({str(t): (lambda t=t: fused(t)) for t in (64, 128, 256)})
        row = {"rays": ray_count, "sites": limit, "dense_phase_bytes": int(matrix.nbytes), "arms": {}}
        q, x, h, d, a = [cp.asnumpy(arg) for arg in (rays, pos, kz, depth, sources)]
        reference = np.exp(1j*(h[:, None]*d[None, :]-q@x.T)) @ a
        scale = max(np.max(abs(reference), initial=0), np.finfo(float).tiny)
        for method in methods.values():
            method()
        timings = {k: [] for k in methods}
        for index in range(6):
            order = list(methods) if index%2 == 0 else list(reversed(methods))
            for name in order:
                data, time = clock(cp, methods[name])
                signed = cp.asnumpy(data)-reference
                worst = np.max(abs(signed), initial=0)/scale
                assert worst < 1e-10
                timings[name].append(time)
                row["arms"][name] = {"worst_scaled_complex_error": worst, "paired_ms": timings[name],
                                     "median_wall_ms": median(t[0] for t in timings[name])}
        if ray_count:
            _, took = clock(cp, lambda: plan.jones(region, return_paths=True))
            row["whole_jones_wall_event_ms"] = took
            assert plan.last_recipe == "compact"
        np.savez(output/f"path-{ray_count}-{limit}.npz", reference=reference, result=cp.asnumpy(result))
        rows.append(row)
        print(ray_count, limit, {k: round(v["median_wall_ms"], 3) for k, v in row["arms"].items()}, flush=True)
    return {"first_module_lookup_ms": compile_ms, "rows": rows}


def graph(cp, packet):
    _, _, array = inputs(packet, 33, 612)
    q, pos, kz, depth, sources = array
    nz, rays = len(pos), len(q)
    module = cp.RawModule(code=SOURCE, options=("--std=c++11",))
    kernel = module.get_function("phases")
    result = cp.empty((rays, nz), dtype=cp.complex128)
    stream = cp.cuda.Stream(non_blocking=True)
    call = lambda: kernel(((rays*nz+127)//128,), (128,),
                          (q, pos, kz, depth, np.int32(rays), np.int32(nz), result))
    stream.wait_event(cp.cuda.get_current_stream().record())
    with stream:
        for _ in range(3):
            call()
        stream.synchronize()
        start = perf_counter()
        stream.begin_capture()
        call()
        captured = stream.end_capture()
        prepare_ms = (perf_counter()-start)*1000
        pairs = []
        for index in range(16):
            q[:, 0] += 1e-6*(index+1)
            answers = [None, None]
            for arm in ((0, 1) if index%2 == 0 else (1, 0)):
                _, time = clock(cp, call if arm == 0 else lambda: captured.launch(stream))
                answers[arm] = (result.copy(), time)
            cp.testing.assert_array_equal(answers[0][0], answers[1][0])
            pairs.append([entry[1] for entry in answers])
        tail_count = rays-2
        tail = cp.empty((tail_count, nz), dtype=cp.complex128)
        unpack = lambda: kernel(((tail_count*nz+127)//128,), (128,),
                                (q[:tail_count], pos, kz[:tail_count], depth, np.int32(tail_count), np.int32(nz), tail))
        unpack()
        cp.testing.assert_array_equal(tail, result[:tail_count])
        caught = False
        stream.begin_capture()
        try:
            call()
            raise RuntimeError("deliberate application exception during capture")
        except RuntimeError:
            caught = True
        finally:
            stream.end_capture()
        original = result.copy()
        call()
        cp.testing.assert_array_equal(result, original)
        stream.synchronize()
    return {"capture_ms": prepare_ms, "pairs_wall_event_ms": pairs,
            "median_wall_ratio": median(pair[0][0]/pair[1][0] for pair in pairs),
            "tail_shape": [tail_count, nz], "tail_direct_passed": True,
            "capture_exception_recovered": caught, "shape": [rays, nz]}


def main():
    import cupy as cp

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir()
    result = screen(cp, args.packet, args.output)
    result["graph"] = graph(cp, args.packet)
    (args.output/"screen.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
