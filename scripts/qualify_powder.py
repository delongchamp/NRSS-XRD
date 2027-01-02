"""Race the installed continuous-spin solvers against frozen independent arrays."""

import argparse
import csv
from functools import lru_cache
from hashlib import file_digest
import importlib.util
import json
from math import prod
import os
from pathlib import Path
import platform
import sys
from threading import Event, Thread
from time import perf_counter
from zipfile import ZipFile

import numpy as np

import NRSS_XRD as xrd
from NRSS_XRD._born_resources import BornResources
from NRSS_XRD.backends import resolve_backend
from NRSS_XRD.conventions import rotation

METHODS = ("direct", "fourier_bessel", "split_fft")


def digest(file):
    with file.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def json_file(file):
    return json.loads(file.read_text())


def record(file, data):
    file.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
    temp = file.with_suffix(".tmp")
    temp.write_text(payload)
    temp.replace(file)


@lru_cache(maxsize=1)
def installed_wheel(wheel):
    """Check all installed package bytes against the nominated wheel."""
    root = Path(xrd.__file__).resolve().parent
    if root.parent.name != "site-packages":
        raise ValueError(f"qualification requires an installed wheel, found {root}")
    with ZipFile(wheel) as archive:
        sources = [n for n in archive.namelist() if n.startswith("NRSS_XRD/") and not n.endswith("/")]
        if not sources or any((root.parent / name).read_bytes() != archive.read(name) for name in sources):
            raise ValueError("installed distribution differs from requested wheel")
    return digest(wheel)


def rss_bytes():
    with open("/proc/self/status") as status:
        for line in status:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("process RSS is unavailable")


class Peaks:
    """Sample absolute RSS and occupied VRAM on the assigned device."""

    def __init__(self, backend):
        self.backend = backend
        self.stop = Event()
        self.samples = []
        self.error = None
        self.time_base = perf_counter()

    def sample(self):
        backend = self.backend
        host = rss_bytes()
        gpu, total, pool_used, pool_reserved = (0, 0, 0, 0)
        if backend.name == "cupy":
            xp = backend.xp
            with backend.context():
                free, total = xp.cuda.runtime.memGetInfo()
                pool = xp.get_default_memory_pool()
                gpu, pool_used, pool_reserved = total - free, pool.used_bytes(), pool.total_bytes()
        self.samples.append((perf_counter()-self.time_base, host, gpu, total, pool_used, pool_reserved))

    def run(self):
        try:
            while not self.stop.wait(.008):
                self.sample()
        except Exception as exc:
            self.error = exc

    def __enter__(self):
        self.sample()
        self.thread = Thread(target=self.run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, kind, value, traceback):
        self.stop.set()
        self.thread.join()
        self.sample()
        if kind is None and self.error is not None:
            raise self.error

    def evidence(self):
        return {
            "columns": ["seconds", "rss_bytes", "vram_occupied_bytes", "vram_total_bytes", "pool_live", "pool_reserved"],
            "samples": self.samples,
            "host_peak_bytes": max(row[1] for row in self.samples),
            "gpu_peak_bytes": max(row[2] for row in self.samples),
        }


def execution_info(dataset, method, backend):
    provenance = json.loads(dataset.attrs["provenance_json"])
    info = provenance["powder_2d"]
    if info["executed_backend"] != backend or info["selected_methods"] != [method]:
        raise ValueError("unexpected execution route")
    if info["requested_backend"] != backend or info["requested_method"] != method:
        raise ValueError("unexpected captured route")
    if [attempt["status"] for attempt in info["attempts"]] != ["completed"]:
        raise ValueError("qualification cannot credit a recovered or substituted attempt")
    if not 1 <= info["max_refinements"] or not 0 <= info["max_comparison_ratio"] <= 1:
        raise ValueError("convergence proof is absent")
    kernel = {"numpy": ("numpy-miller" if method == "fourier_bessel" else "numpy"),
              "cupy": ("cuda-miller" if method == "fourier_bessel" else "cuda-fused-phase")}[backend]
    if set(info["numerical_kernels"]) != {kernel}:
        raise ValueError("installed kernel differs from the race candidate")
    return info


def _maximum_or_zero(x, mask):
    return float(np.max(x[mask], initial=0))


def _line_features(q, power):
    """Measure peak and FWHM when both half-height crossings are observed."""
    peak = int(np.argmax(power))
    below = np.flatnonzero(power <= power[peak] / 2)
    left, right = below[below < peak], below[below > peak]
    if not left.size or not right.size or power[peak] == 0:
        return q[peak], None
    i, j = int(left[-1]), int(right[0])
    half = power[peak] / 2
    low = np.interp(half, power[i:i + 2], q[i:i + 2])
    high = np.interp(half, power[j - 1:j + 1][::-1], q[j - 1:j + 1][::-1])
    return q[peak], high - low


def _line_diagnostics(dataset, observed, expected):
    if dataset.I_analyzed.dims[1:-2] != ("ray",):
        return []
    findings = []
    for scan, rays in enumerate(dataset.q_lab_xyz.values):
        q = np.linalg.norm(rays, axis=-1)
        if not dataset.valid.values[scan].all() or not np.all(np.diff(q) > 1e-12):
            continue
        interval = np.max(np.diff(q))
        for channel in np.ndindex(observed.shape[-2:]):
            index = (scan, slice(None), *channel)
            left, w_left = _line_features(q, expected[index])
            right, w_right = _line_features(q, observed[index])
            err = None if w_left is None or w_right is None else abs(w_right - w_left)
            if abs(right - left) > interval or (err is not None and err > interval):
                raise ValueError("radial peak location or FWHM differs by more than one output bin")
            findings.append(dict(scan=scan, channel=channel, peak_Ainv=left, fwhm_Ainv=w_left,
                                 max_spacing_Ainv=interval, peak_error_Ainv=abs(right-left), width_error_Ainv=err))
    return findings


def compare(dataset, reference, copies, *, probe=None):
    """Apply the CP2D gates on original support and original native normalization."""
    analyzed = np.asarray(dataset.I_analyzed)
    expected = reference["I_analyzed"]
    valid = np.asarray(dataset.valid)
    if not np.array_equal(valid, reference["valid"]):
        raise ValueError("physical support differs")
    if analyzed.dtype != np.float64 or analyzed.shape != expected.shape:
        raise ValueError("FP64 analyzer shape differs")
    np.testing.assert_array_equal(dataset.scan, np.arange(len(reference["energy_eV"])))
    np.testing.assert_array_equal(dataset.energy_eV, reference["energy_eV"])
    np.testing.assert_array_equal(dataset.analyzer, ["s", "p"])
    np.testing.assert_array_equal(dataset.incident, np.arange(analyzed.shape[-1]))
    if dataset.I_analyzed.attrs["units"] != "electron^2":
        raise ValueError("native intensity units differ")
    if "q_lab_xyz" in dataset.coords:
        np.testing.assert_array_equal(dataset.q_lab_xyz, reference["q_xyz"])
    if "support" in dataset:
        np.testing.assert_array_equal(dataset.support, reference["computed"])
    elif "solid_angle_sr" in dataset:
        np.testing.assert_array_equal(dataset.solid_angle_sr, reference["omega"])
    if "solid_angle_sr" in dataset and "support" in dataset:
        np.testing.assert_array_equal(np.broadcast_to(dataset.solid_angle_sr, valid.shape), reference["omega"])
    if not np.all(np.isfinite(analyzed[valid])) or not np.all(np.isnan(analyzed[~valid])):
        raise ValueError("valid/invalid entries have unexpected finiteness")
    if np.any(analyzed[valid] < 0):
        raise ValueError("negative projected power")
    raw = np.einsum("...ab,a->...b", analyzed, dataset.analyzer_transmission.values)
    np.testing.assert_allclose(dataset.I_raw, raw, rtol=1e-14, atol=1e-13, equal_nan=True)
    reference_raw = reference["I_raw"]
    delta = abs(analyzed - expected) / copies
    scale_dims = tuple(range(1, expected.ndim - 2))
    peak = np.nanmax(abs(expected), axis=scale_dims, keepdims=True) / copies
    sibling = peak.max(axis=(-2, -1), keepdims=True)
    scale = np.where(peak > 0, peak, np.where(sibling > 0, sibling, 1))
    physical = np.broadcast_to(valid[..., None, None], analyzed.shape)
    weak = ((abs(expected) / copies < 1e-4 * scale) | (peak == 0)) & physical
    nonweak = ~weak & physical
    weights = reference["weights"][..., None, None]
    integral = reference["integral"]
    if "I_analyzed_integral" in dataset:
        result_integral = dataset.I_analyzed_integral.values
        sum_analyzer = np.einsum("...ab,a->...b", result_integral, dataset.analyzer_transmission.values)
        np.testing.assert_allclose(dataset.I_integral, sum_analyzer, atol=1e-13, rtol=1e-14, equal_nan=True)
    else:
        result_integral = analyzed * weights
        if "I_pixel_solid_angle" in dataset:
            np.testing.assert_allclose(dataset.I_pixel_solid_angle, raw * weights[..., 0],
                                       rtol=1e-14, atol=1e-13, equal_nan=True)
    int_obs = np.nansum(result_integral, axis=scale_dims, keepdims=True) / copies
    int_ref = np.nansum(integral, axis=scale_dims, keepdims=True) / copies
    area = np.sum(np.where(valid[..., None, None], weights, 0), axis=scale_dims, keepdims=True)
    integrated = abs(int_obs - int_ref) / np.maximum(abs(int_ref), 1e-12 * scale * area)
    dark = int_ref == 0
    if np.any(abs(int_obs)[dark] > np.broadcast_to(1e-8 * area, int_obs.shape)[dark]):
        raise ValueError("nonzero integral on a dark channel")
    roi_error = None
    if probe is not None:
        roi = valid & probe
        total = np.sum(result_integral[roi], axis=0)
        target = np.sum(integral[roi], axis=0)
        np.testing.assert_allclose(total, target, rtol=1e-9, atol=1e-8 * copies)
        roi_error = float(abs(total-target).max() / copies)
    relative = delta[nonweak] / (abs(expected[nonweak]) / copies)
    raw_floor = np.nanmax(abs(reference_raw), axis=scale_dims, keepdims=True) / copies
    raw_scaled = np.nanmax(abs(raw - reference_raw) / copies / np.maximum(raw_floor, 1e-12))
    metrics = dict(
        peak_scaled=_maximum_or_zero(delta/scale, physical), weak_scaled=_maximum_or_zero(delta/scale, weak),
        weak_abs=_maximum_or_zero(delta, weak), resolved_relative=float(relative.max(initial=0)),
        integrated_scaled=float(integrated.max()), imag_scaled=0.,
    )
    if raw_scaled > 1e-9:
        raise ValueError("native raw reduction disagrees with independent powers")
    return metrics, {"valid_points": int(physical.sum()), "weak_points": int(weak.sum()),
                     "resolved_points": int(nonweak.sum()), "channel_peaks_e2_cell": scale.reshape(len(scale), -1).tolist(),
                     "native_raw_scaled": float(raw_scaled), "roi_abs_cell": roi_error,
                     "radial_features": _line_diagnostics(dataset, analyzed, expected),
                     "imaginary": "powers built by magnitude squares and real contractions"}


def physical_invariants(work, method, backend):
    """Rebase the poles and translate the motif and domain on held-out actual rays."""
    ex = work.experiments[0]
    reference = work.build(None, "numpy").prepare()
    if reference.panel_geometry is not None:
        all_rays = reference.panel_geometry.coords["k_out_unit"][1].reshape(-1, 3)
    else:
        all_rays = reference.powder_geometry.rays.reshape(-1, 3)
    ids = np.unique(np.linspace(0, len(all_rays) - 1, 7, dtype=int))
    rays = all_rays[ids]
    job = work.build(method, backend)
    options = dict(f0_mode=ex.f0_mode, apply_displacements=ex.apply_displacements,
                   specimen_rotation=ex.specimen_rotation, analyzer_weights=ex.analyzer_weights,
                   analyzer_basis=ex.analyzer_basis)
    job.experiment = xrd.Experiment.powder_rays(rays, domain=ex.domain, **options)
    baseline = job.run()
    source = job.crystal
    phase_translation = [3.4, -2.7, 4.1]
    job.crystal = xrd.Crystal(source.positions_A + phase_translation, cell=source.cell_A, site_ids=source.site_ids,
                              elements=source.elements, occupancy=source.occupancy, displacement_A2=source.displacement_A2)
    domain = ex.domain
    shifted = xrd.FiniteDomain(domain.repeats, domain.repeat_vectors_A, origin_A=domain.origin_A + [1.5, 8.2, -1.])
    job.experiment = xrd.Experiment.powder_rays(rays[::-1], domain=shifted, **options)
    base = job.texture.base
    axis = job.texture.axis
    pose = (rotation(axis, 34.368) @ base.rotations)[::-1]
    job.texture = xrd.Texture.powder_2d(base=xrd.Texture(pose, weights=base.weights[::-1], valid=base.valid[::-1]),
                                       axis=axis, method=method, rtol=job.texture.rtol, atol=job.texture.atol)
    job.backend_options = dict(job.backend_options) | {"workspace_bytes": 32 << 20}
    rebased = job.run()
    assert baseline.I_analyzed.dims == rebased.I_analyzed.dims
    compare_power = rebased.I_analyzed.values[:, ::-1]
    np.testing.assert_allclose(compare_power/prod(domain.repeats), baseline.I_analyzed.values/prod(domain.repeats),
                               rtol=5e-10, atol=5e-9)
    np.testing.assert_array_equal(rebased.q_lab_xyz.values[:, ::-1], baseline.q_lab_xyz.values)
    np.testing.assert_array_equal(rebased.incident_jones_xyz, baseline.incident_jones_xyz)
    return dict(rays=ids.tolist(), spin_offset_deg=34.368, specimen_translation_A=phase_translation,
                max_translation_difference_e2_cell=float(abs(compare_power - baseline.I_analyzed.values).max()/prod(domain.repeats)),
                before=execution_info(baseline, method, backend), after=execution_info(rebased, method, backend))


def perform(work, method, medium, workload):
    job = None
    if workload == "prepared":
        job = work.build(method, medium.name)
        prepared = job.prepare()
    outputs = []
    with medium.context():
        medium.synchronize()
        start_event = finish_event = None
        if medium.name == "cupy":
            start_event, finish_event = medium.xp.cuda.Event(), medium.xp.cuda.Event()
            start_event.record()
        started = perf_counter()
        if job is None:
            job = work.build(method, medium.name)
        if workload == "prepared":
            outputs.append(prepared.run().to_xarray())
        else:
            for step, exposure in enumerate(work.experiments):
                if step:
                    job.experiment = exposure
                outputs.append(job.run())
        if finish_event is not None:
            finish_event.record()
        medium.synchronize()
        milliseconds = 1000 * (perf_counter() - started)
        event_ms = None if start_event is None else float(medium.xp.cuda.get_elapsed_time(start_event, finish_event))
    return outputs, milliseconds, event_ms


def specifications(args):
    plan = json_file(args.plan)
    if plan["schema"] != "cp2d-1" or tuple(plan["methods"]) != METHODS:
        raise ValueError("wrong continuous-spin plan")
    cases = {c["id"]: c for c in plan["cases"]}
    with args.schedule.open() as file:
        rows = list(csv.DictReader(file))
    matches = [r for r in rows if r["case"] == args.case and r["split"] == args.split and r["backend"] == args.backend]
    expected = plan["cycles"] if args.split == "primary" else plan["cycles"][::-1]
    actual = [tuple(int(r[x]) for x in ("cycle", "position")) + (r["method"],) for r in matches]
    if actual != [(i, j, a) for i, items in enumerate(expected, 1) for j, a in enumerate(items, 1)]:
        raise ValueError("wrong or incomplete schedule")
    if any(r["workload"] != cases[args.case]["workload"] for r in matches):
        raise ValueError("schedule workload differs")
    return plan, cases[args.case]["workload"], matches


def load_fixture(file):
    spec = importlib.util.spec_from_file_location("powder_measurement_inputs", file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def qualify(args):
    plan, workload, schedule = specifications(args)
    wheel_sha = installed_wheel(args.wheel)
    medium = resolve_backend(args.backend)
    if any(os.getenv(v) != "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")):
        raise ValueError("start qualification with a single BLAS and OpenMP thread")
    fixture = load_fixture(args.fixture)
    work = fixture.workload(args.case, args.split)
    files = [args.oracles / f"{args.case}-{args.split}-{i}.npz" for i in range(len(work.experiments))]
    oracle_certificate = args.oracles / f"{args.case}-{args.split}.json"
    for certificate in json_file(oracle_certificate):
        if certificate["maximum_peak_scaled"] >= 1e-11 or certificate["weak_absolute_cell"] >= 1e-9:
            raise ValueError("uncertain independent oracle")
    references = []
    for file in files:
        with np.load(file) as source:
            references.append(dict(source))
    live_runtime = xrd.get_backend_info(args.backend)
    manifest = json_file(args.environment)
    if manifest["backend"] != medium.name or manifest["python"] != platform.python_version():
        raise ValueError("environment manifest differs from this process")
    if live_runtime.get("device_uuid") not in manifest["authorized_devices"]:
        raise ValueError("process is outside the authorized device set")
    if manifest["libraries"]["numpy"] != np.__version__ or manifest["libraries"][medium.name] != medium.xp.__version__:
        raise ValueError("locked numerical libraries differ")
    if any(os.getenv(k) != v for group in ("threads", "limits") for k, v in manifest[group].items()):
        raise ValueError("environment threads or memory limits differ")
    resources = BornResources(medium)
    environment_sha = digest(args.environment)
    binding = {
        "wheel_sha256": wheel_sha, "plan_sha256": digest(args.plan), "schedule_sha256": digest(args.schedule),
        "environment_sha256": environment_sha, "runtime": live_runtime, "fixture_sha256": digest(args.fixture),
        "oracle_sha256": {p.name: digest(p) for p in [*files, oracle_certificate]},
        "physical_inputs_sha256": {p.name: digest(p) for p in fixture.RACE_INPUTS},
        "runner_sha256": digest(Path(__file__)), "case": args.case, "split": args.split, "backend": args.backend,
        "workload": workload,
    }
    scope = f"{args.case}-{args.split}-{args.backend}"
    state_path = args.output / "raw" / f"{scope}.json"
    state = {"binding": binding, "guards": {}, "samples": []}
    if state_path.exists():
        state = json_file(state_path)
        if state["binding"] != binding:
            raise ValueError(f"stale evidence at {state_path}; start another race directory")
    for method in METHODS:
        if method not in state["guards"]:
            head = resources.read()
            if medium.name == "cupy":
                with medium.context():
                    free, total = medium.xp.cuda.runtime.memGetInfo()
                device_limit = total-free+head.device
            else:
                device_limit = 0
            try:
                started = perf_counter()
                with Peaks(medium) as monitor:
                    invariants = physical_invariants(work, method, medium.name)
                    output, _, _ = perform(work, method, medium, workload)
                metrics = [compare(ds, ref, prod(repeats), probe=work.probe)
                           for ds, ref, repeats in zip(output, references, work.repeats, strict=True)]
                infos = [execution_info(ds, method, medium.name) for ds in output]
                if args.case == "C09" and method == "split_fft" and infos[-1]["cache_hits"] == 0:
                    raise ValueError("no compatible motif reuse across the return to the first lattice")
                _gate_metrics(plan, metrics)
                peaks = monitor.evidence()
                host_limit = head.host + (head.rss_bytes or 0)
                if peaks["host_peak_bytes"] > host_limit or peaks["gpu_peak_bytes"] > device_limit:
                    raise MemoryError("observed peak exceeded admitted allowance")
                guard = dict(status="passed", checks={flag: True for flag in plan["flags"]},
                             metrics=metrics, invariants=invariants, dispatch=infos,
                             host_limit_bytes=host_limit, gpu_limit_bytes=device_limit,
                             peaks=peaks, guard_seconds=perf_counter()-started)
            except Exception as error:
                guard = dict(status="failed", reason=f"{type(error).__name__}: {error}", peaks=monitor.evidence())
            state["guards"][method] = guard
            record(state_path, state)
            print(scope, "guard", method, guard["status"], guard.get("reason", ""), flush=True)
    seen = {(row["cycle"], row["position"]): row for row in state["samples"]}
    for item in schedule:
        method = item["method"]
        key = int(item["cycle"]), int(item["position"])
        if key in seen or state["guards"][method]["status"] != "passed":
            continue
        try:
            with Peaks(medium) as monitor:
                output, wall, device = perform(work, method, medium, workload)
            diagnostics = [execution_info(ds, method, medium.name) for ds in output]
            errors = [compare(ds, ref, prod(repeats), probe=work.probe)
                      for ds, ref, repeats in zip(output, references, work.repeats, strict=True)]
            _gate_metrics(plan, errors)
            sample = dict(cycle=key[0], position=key[1], actual_backend=medium.name, actual_method=method,
                          wall_ms=wall, device_elapsed_ms=device, fallback=False, dispatch=diagnostics, metrics=errors,
                          peaks=monitor.evidence())
            guard = state["guards"][method]
            for resource in ("host", "gpu"):
                if sample["peaks"][f"{resource}_peak_bytes"] > guard[f"{resource}_limit_bytes"]:
                    raise MemoryError(f"timed {resource} peak exceeded admitted allowance")
            state["samples"].append(sample)
            print(scope, "cycle", *key, method, f"{wall:.2f} ms", flush=True)
        except Exception as error:
            state["guards"][method].update(status="failed", reason=f"{type(error).__name__}: {error}")
            print(scope, "cycle", *key, method, "failed", str(error), flush=True)
        record(state_path, state)
    write_proofs(args.output, scope, state)


def _gate_metrics(plan, comparisons):
    for metrics, detail in comparisons:
        for key, limit in plan["caps"].items():
            if not 0 <= metrics[key] <= limit:
                raise ValueError(f"numerical gate {key} failed: {metrics[key]:g} > {limit:g}")


def write_proofs(destination, scope, state):
    for method, guard in state["guards"].items():
        object_path = destination / "proof" / f"{scope}-{method}.json"
        cycles = sorted((i for i in state["samples"] if i["actual_method"] == method), key=lambda i: i["cycle"])
        record(object_path, {"binding": state["binding"], "method": method, "guard": guard, "cycles": cycles})


def summarize(args):
    plan = json_file(args.plan)
    wheel = installed_wheel(args.wheel)
    fixture = load_fixture(args.fixture)
    physical = {file.name: digest(file) for file in fixture.RACE_INPUTS}
    environments = {backend: digest(getattr(args, f"{backend}_environment")) for backend in plan["backends"]}
    common = {"wheel_sha256": wheel, "plan_sha256": digest(args.plan), "schedule_sha256": digest(args.schedule),
              "runner_sha256": digest(Path(__file__)), "fixture_sha256": digest(args.fixture),
              "physical_inputs_sha256": physical}
    rows = []
    for case in plan["cases"]:
        for split in plan["splits"]:
            for backend in plan["backends"]:
                scope = f"{case['id']}-{split}-{backend}"
                raw_path = args.output / "raw" / f"{scope}.json"
                if not raw_path.is_file():
                    continue
                state = json_file(raw_path)
                for method in plan["methods"]:
                    file = args.output / "proof" / f"{scope}-{method}.json"
                    if not file.is_file():
                        continue
                    proof = json_file(file)
                    b, guard, cycles = (proof[n] for n in ("binding", "guard", "cycles"))
                    checked = common | {"case": case["id"], "split": split, "backend": backend,
                                        "workload": case["workload"], "environment_sha256": environments[backend]}
                    if proof["method"] != method or any(b[k] != v for k, v in checked.items()):
                        raise ValueError(f"incorrect proof binding {file}")
                    observed = sorted((r for r in state["samples"] if r["actual_method"] == method),
                                      key=lambda r: r["cycle"])
                    if b != state["binding"] or guard != state["guards"][method] or cycles != observed:
                        raise ValueError(f"proof disagrees with raw evidence {file}")
                    if any(digest(args.oracles / name) != expected for name, expected in b["oracle_sha256"].items()):
                        raise ValueError(f"changed oracle in {file}")
                    row = dict(case=case["id"], split=split, backend=backend, method=method, wheel_sha256=wheel,
                               environment_sha256=b["environment_sha256"], proof=file.relative_to(args.output).as_posix(),
                               proof_sha256=digest(file))
                    if guard["status"] == "failed":
                        row.update(status="failed", cycles=[], reason=guard["reason"])
                    else:
                        if [c["cycle"] for c in cycles] != list(range(1, 7)) or any(
                            c["actual_backend"] != backend or c["actual_method"] != method or c["fallback"]
                            for c in cycles
                        ):
                            raise ValueError(f"missing or substituted timed runs {file}")
                        actual_positions = [c["position"] for c in cycles]
                        orders = plan["cycles"] if split == "primary" else plan["cycles"][::-1]
                        if actual_positions != [p.index(method) + 1 for p in orders]:
                            raise ValueError(f"schedule mismatch in evidence {file}")
                        evidence = guard["metrics"] + [r for c in cycles for r in c["metrics"]]
                        _gate_metrics(plan, evidence)
                        metrics = {name: max(m[name] for m, _ in evidence) for name in plan["caps"]}
                        row.update(status="measured", checks=guard["checks"], metrics=metrics, cycles=[
                            {k: c[k] for k in ("cycle", "position", "wall_ms", "actual_method", "actual_backend", "fallback")}
                            for c in cycles
                        ])
                        for resource in ("host", "gpu"):
                            peak = f"{resource}_peak_bytes"
                            limit = f"{resource}_limit_bytes"
                            row[peak] = max(guard["peaks"][peak], *(c["peaks"][peak] for c in cycles))
                            row[limit] = guard[limit]
                            if row[peak] > row[limit]:
                                raise ValueError(f"memory evidence exceeds bounds {file}")
                    rows.append(row)
    record(args.output/"summary.json", dict(schema=plan["schema"], plan_sha256=digest(args.plan),
                                            wheel_sha256=wheel, environment=environments, rows=rows))
    print(f"{len(rows)} rows, {sum(len(r['cycles']) for r in rows)} measured slots", flush=True)
    if len(rows) != 120 or any(r["status"] != "measured" for r in rows):
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "schedule", "wheel", "output", "oracles"):
        parser.add_argument(f"--{name}", required=True, type=lambda s: Path(s).resolve())
    choices = parser.add_subparsers(dest="command", required=True)
    scope = choices.add_parser("run")
    scope.add_argument("--fixture", type=lambda s: Path(s).resolve(), required=True)
    scope.add_argument("--environment", type=lambda s: Path(s).resolve(), required=True)
    scope.add_argument("--case", required=True)
    scope.add_argument("--split", choices=("primary", "holdout"), required=True)
    scope.add_argument("--backend", choices=("numpy", "cupy"), required=True)
    summary = choices.add_parser("summarize")
    for name in ("fixture", "numpy-environment", "cupy-environment"):
        summary.add_argument(f"--{name}", type=lambda s: Path(s).resolve(), required=True)
    args = parser.parse_args()
    qualify(args) if args.command == "run" else summarize(args)


if __name__ == "__main__":
    main()
