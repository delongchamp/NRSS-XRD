"""Verify compact complex path sums and peak usage across physical tile boundaries."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from NRSS_XRD import LayeredScattering
from check_panel_scaling import setup
from cuda_allocation_trace import DeviceTrace


def compare(fixture, directions, backend, n, budget, recipe, trace):
    stack, energy, beam, region, _ = fixture
    rays = directions[np.linspace(0, len(directions)-1, n, dtype=int)]
    common = dict(backend=backend, recipe="compact")
    baseline = LayeredScattering(stack, energy, beam.k_in, rays, **common)
    medium = baseline.backend
    expected = medium.to_host(baseline.jones(region, return_paths=True))
    if n == 257:
        momentum = medium.to_host(baseline.jones_momentum(region))
        np.testing.assert_allclose(expected, momentum, rtol=2e-10, atol=3e-12*abs(momentum).max())
    plan = LayeredScattering(stack, energy, beam.k_in, rays, backend=backend, recipe=recipe,
                             trial_workspace_bytes=budget)
    parts = []
    original_reuse = plan._reuse_paths

    def record(layer, sites, index, lateral, *, fused=False):
        parts.append(len(sites[0]))
        return original_reuse(layer, sites, index, lateral, fused=fused)

    medium.synchronize()
    if trace is not None:
        medium.xp.get_default_memory_pool().free_all_blocks()
    elapsed = []
    with (trace if trace is not None else nullcontext()):
        if trace is not None:
            trace.mark("baseline")
        with patch.object(plan, "_reuse_paths", record):
            for _ in range(3):
                begin = perf_counter()
                actual = plan.jones(region, return_paths=True)
                medium.synchronize()
                elapsed.append(perf_counter()-begin)
        if trace is not None:
            trace.mark("end")
    residual = medium.to_host(actual)-expected
    worst = np.unravel_index(abs(residual).argmax(), residual.shape)
    limit = plan._site_limit()
    split = [min(region.motif_size-i, limit) for i in range(0, region.motif_size, limit)]
    assert parts == split*3, (parts, split)
    assert abs(residual[worst]) < 2e-11*abs(expected).max()
    return dict(rays=n, motif=region.motif_size, recipe=recipe, actual=plan.last_recipe, budget_bytes=budget,
                site_limit=limit, partitions=split, conservative_tile_bytes=512*n*max(split),
                one_dense_complex_plane_bytes=16*n*max(split), wall_s=elapsed,
                rays_per_s=(n/np.asarray(elapsed)).tolist(),
                signed_residual_at_peak=[float(residual[worst].real), float(residual[worst].imag)],
                peak_index=list(map(int, worst)), scaled=float(abs(residual[worst])/abs(expected).max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=("numpy", "cupy"), required=True)
    parser.add_argument("--trace-library", type=Path)
    parser.add_argument("--trial", type=int, choices=range(9))
    args = parser.parse_args()
    args.output.mkdir()
    fixture = setup(args.packet, 172)
    directions = fixture[-1].geometry(fixture[2], [fixture[1]]).k_out_unit.values.reshape(-1, 3)
    mib = 2**20
    trials = [(n, 256*mib, "compact") for n in (257, 1024, 2049, 4096, 8192)]
    trials += [(33, mib, "compact"), (2049, 512*2049*611, "compact"), (2049, 512*2049*612, "compact")]
    if args.backend == "cupy":
        trials.append((2049, 256*mib, "compact_fused"))
    output = []
    for index, (n, workspace, recipe) in enumerate(trials):
        if args.trial is not None and index != args.trial:
            continue
        trace = DeviceTrace(args.trace_library, args.output/f"trace-{index}") if args.trace_library else None
        item = compare(fixture, directions, args.backend, n, workspace, recipe, trace)
        output.append(item)
        print(recipe, n, item["partitions"], item["scaled"], flush=True)
    with (args.output/"tiles.json").open("x") as handle:
        json.dump(output, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
