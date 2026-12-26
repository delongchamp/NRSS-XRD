"""Count public layered solves, synchronization and actual host output transfers."""

import argparse
from collections import Counter, defaultdict
from functools import wraps
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

from NRSS_XRD import DetectorPanel, LayerStack, LayeredScattering, layered_panel
from NRSS_XRD.backends import resolve_backend
from NRSS_XRD.results import DiffractionResult
from check_panel_scaling import setup


def controls(packet, pitch, backend, full):
    stack, energy, beam, region, panel = setup(packet, pitch)
    if not full:
        panel = DetectorPanel((103, 17), [145., .04, 29.], panel.pitch_mm, u_hat=panel.u_hat, v_hat=panel.v_hat)
    energies = [energy] if full else [energy, energy-1.6, energy]
    stats = defaultdict(lambda: dict(calls=0, wall_s=0.))
    modes, c_calls = Counter(), Counter()
    transferred, copied_arrays = 0, 0
    medium = resolve_backend(backend)
    xp = medium.xp

    def measured(original, name):
        @wraps(original)
        def inner(*args, **kwargs):
            nonlocal transferred, copied_arrays
            if name == "stack.solve":
                illumination = np.ndim(args[2]) == 0
                modes[(float(args[1]), "incidence" if illumination else "exit", args[3])] += 1
            if name == "backend.to_host" and backend == "cupy" and isinstance(args[1], xp.ndarray):
                transferred += args[1].nbytes
                copied_arrays += 1
            start = perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                row = stats[name]
                row["calls"] += 1
                row["wall_s"] += perf_counter()-start
        return inner

    def profile(frame, event, func):
        if event != "c_call":
            return
        name = func.__name__
        if name in {"synchronize", "launchKernel", "memcpy", "memcpyAsync", "get"}:
            module = str(func.__module__ or type(getattr(func, "__self__", None)).__module__)
            if module.startswith(("cupy", "cupy_backends")):
                c_calls[f"{module}.{name}"] += 1

    typed = type(medium)
    evidence = [
        (DetectorPanel, "geometry", "detector.geometry"), (LayerStack, "solve", "stack.solve"),
        (LayeredScattering, "_with_rays", "solver.exit_child"), (LayeredScattering, "jones", "solver.jones"),
        (typed, "to_host", "backend.to_host"), (typed, "synchronize", "backend.synchronize"),
        (DiffractionResult, "to_xarray", "result.to_xarray"),
    ]
    local = dict(backend=backend, recipe="compact", return_xarray=False, analyzer_basis=[0., 1., .2], ray_block=2049)
    layered_panel(stack, energies[:1], beam, DetectorPanel((2, 3), [145., 0., 5.], panel.pitch_mm), [region], **local)

    from contextlib import ExitStack

    with ExitStack() as patches:
        for owner, attribute, label in evidence:
            patches.enter_context(patch.object(owner, attribute, measured(getattr(owner, attribute), label)))
        if backend == "cupy":
            sys.setprofile(profile)
        start = perf_counter()
        try:
            native = layered_panel(stack, energies, beam, panel, [region], **local)
            after_native = perf_counter()
            product = native.to_xarray()
        finally:
            if backend == "cupy":
                sys.setprofile(None)
        finished = perf_counter()
    incident = {f"{energy_eV}/{pol}": count for (energy_eV, incoming, pol), count in modes.items()
                if incoming == "incidence"}
    assert len(incident) == 2*len(set(energies)) and set(incident.values()) == {1}
    if len(energies) == 3:
        np.testing.assert_array_equal(product.I_analyzed.values[0], product.I_analyzed.values[2])
    return {
        "backend": backend, "shape": list(panel.shape), "energy_eV": energies,
        "native_wall_s": after_native-start, "host_materialization_wall_s": finished-after_native,
        "profile_inclusive_wall_s": stats, "incident_once_per_polarization": incident,
        "outgoing_stack_solves": sum(n for (_, role, _), n in modes.items() if role == "exit"),
        "host_transfer_bytes": transferred, "host_transfer_arrays": copied_arrays,
        "observed_python_cuda_c_calls": c_calls,
        "note": "Profiled stages are inclusive. Native output and subsequent host conversion intervals are disjoint.",
        "live_pixels": int(product.valid.sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=("numpy", "cupy"), required=True)
    parser.add_argument("--pitch", choices=(172, 75), type=int, default=172)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    result = controls(args.packet, args.pitch, args.backend, args.full)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
