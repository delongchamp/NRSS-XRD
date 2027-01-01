"""Measure paired prepared and cold Born runs with an independent signed oracle."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter_ns
import tracemalloc
from zipfile import ZipFile

import numpy as np

from NRSS_XRD import Crystal, Diffraction, Experiment, Material, OpticalConstants, get_backend_info
from NRSS_XRD.qualification import activate_contractions, numpy_configuration, package_code_digest


CASES = {"tensor_100x256": (100, 256, 401, 1, "primary"),
         "tensor_103x257": (103, 257, 29, 2, "held_out"),
         "signed_null": (2, 3, 3, 3, "sentinel")}
ARMS = ("einsum", "matmul")
TIMING_SCOPES = ("prepared", "cold_native", "host_dataset")
LIMITS = {"weak_scaled": 2e-12, "resolved_relative": 2e-9, "integrated": 2e-12, "amplitude_scaled": 2e-12}
MEMORY_BUDGET = 512 * 1024**2
POLICY_SHA256 = "32aecd96e7bacdcc98ee082dbed4b1acc76974f05e354585ca4d36789cb0c462"


def digest(data):
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")


def verify_implementation(repository, wheel):
    local = repository / "src/NRSS_XRD"
    entries = {file.relative_to(local).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest() for file in local.rglob("*.py")}
    expected = digest(entries)
    if expected != package_code_digest():
        raise ValueError("installed Python implementation does not match the frozen source")
    if wheel is not None:
        with ZipFile(wheel) as archive:
            contents = {name.split("/", 1)[1]: hashlib.sha256(archive.read(name)).hexdigest()
                        for name in archive.namelist() if name.startswith("NRSS_XRD/") and name.endswith(".py")}
        if digest(contents) != expected:
            raise ValueError("specified wheel does not match the installed Python implementation")
    return expected


def workload(case):
    sites, rays, scans, seed, role = CASES[case]
    rng = np.random.default_rng(seed)
    q = rng.normal(0., 0.45, (rays, 3))
    q[rays//2:rays//2*2] = -q[:rays//2]
    positions = rng.normal(0, 9, (sites, 3))
    delta = rng.uniform(0., 0.12, sites)
    occupancy = rng.uniform(0.45, 1., sites)
    spectra = rng.normal(size=(min(6, sites), 2, 3, 3)) + 1j * rng.normal(size=(min(6, sites), 2, 3, 3)) / 3
    spectra = (spectra + spectra.swapaxes(-2, -1)) / 2
    grid = [2440., 2500.]
    energies = np.linspace(2445, 2490, 2*scans)[::2]
    energies[-1] = energies[0]
    if role == "sentinel":
        positions = np.array([[0., 0., 0.], [np.pi, 0., 0.]])
        q = np.array([[1., 0., 0.], [-1., 0., 0.], [0., 0., 0.]])
        occupancy[:], delta[:], spectra[1] = 1., 0., spectra[0]
    crystal = Crystal(positions, occupancy=occupancy, B_iso_A2=delta)
    materials = {index+1: Material(index+1, f"response {index+1}", OpticalConstants(grid, value)) for index, value in enumerate(spectra)}
    assignment = {site: index % len(materials)+1 for index, site in enumerate(crystal.site_ids)}
    fraction = (energies - grid[0]) / (grid[1] - grid[0])
    constants = spectra[np.arange(sites) % len(materials)]
    response = constants[None, :, 0] + fraction[:, None, None, None] * (constants[None, :, 1] - constants[None, :, 0])
    damping = (q**2).sum(axis=1)[:, None] * delta / (16 * np.pi**2)
    exponent = -(damping + 1j * (q @ positions.T))
    phase = occupancy * (np.exp(exponent.real) * (np.cos(exponent.imag) + 1j * np.sin(exponent.imag)))
    oracle = (phase @ response.reshape(scans, sites, 9)).reshape(scans, rays, 3, 3)
    identity = hashlib.sha256(b"".join(np.ascontiguousarray(array).tobytes() for array in (q, positions, delta, occupancy, energies, spectra))).hexdigest()
    return (crystal, materials, assignment, {"Energies": energies}, Experiment.at_q(q)), oracle, q, energies, identity


def run_millis(function, cuda):
    begin = end = None
    if cuda is not None:
        begin, end = cuda.Event(), cuda.Event()
        begin.record()
    start = perf_counter_ns()
    value = function()
    event_ms = None
    if cuda is not None:
        end.record()
        end.synchronize()
        event_ms = cuda.get_elapsed_time(begin, end)
    return value, (perf_counter_ns() - start) / 1e6, event_ms


def measure_checks(result, expected, q, energies):
    ds = result.to_xarray()
    calculated = ds.F_crystal.values
    np.testing.assert_array_equal(ds.valid, True)
    np.testing.assert_array_equal(ds.support, ds.valid)
    np.testing.assert_array_equal(ds.q_xyz, q)
    np.testing.assert_array_equal(ds.energy_eV, energies)
    assert np.isfinite(calculated).all() and calculated.dtype == np.complex128
    expected_power, actual_power = abs(expected)**2, abs(calculated)**2
    difference = abs(expected_power - actual_power)
    scale = np.max(expected_power)
    resolved = expected_power >= scale * 1e-8
    integral = expected_power.sum(axis=1)
    return {
        "weak_scaled": float(np.max(difference) / scale),
        "resolved_relative": float(np.max(difference[resolved] / expected_power[resolved])),
        "integrated": float(np.max(abs(integral - actual_power.sum(axis=1))) / integral.max()),
        "amplitude_scaled": float(np.max(abs(calculated - expected)) / np.max(abs(expected))),
    }


def simulation(arguments, backend, registry, arm="auto"):
    crystal, materials, assignment, config, experiment = arguments
    return Diffraction(crystal, materials, assignment, config, experiment=experiment, backend=backend,
                       backend_options={"contraction": arm, "recipe_registry": registry})


def verify_dispatch(backend, registry, scopes):
    checks = {}
    for name, scope in scopes.items():
        arguments, oracle, q, energies, fixture = workload(name)
        result = simulation(arguments, backend, registry).run(return_xarray=False)
        assert result.provenance["recipe_scope"] == scope
        assert result.provenance["contraction_selected"] == "matmul"
        errors = measure_checks(result, oracle, q, energies)
        assert all(amount <= LIMITS[key] for key, amount in errors.items()), errors
        checks[name] = {"fixture_sha256": fixture, "dispatch_scope": scope, "errors": errors}
    unmatched = (*arguments[:-1], Experiment.at_q(q[1:]))
    assert simulation(unmatched, backend, registry).run(return_xarray=False).provenance["contraction_selected"] == "einsum"
    assert simulation(arguments, backend, registry, "einsum").run(return_xarray=False).provenance["contraction_selected"] == "einsum"
    return checks


def worker(plan, number, output):
    backend = plan["scope"]["backend"]
    if package_code_digest() != plan["installed_code_sha256"]:
        raise ValueError("worker is using a different installed implementation")
    numpy_configuration()
    cuda = None
    if backend == "cupy":
        import cupy as cp
        cuda = cp.cuda
    print(f"Measuring {backend} session {number}", flush=True)
    rng = np.random.default_rng(1223 + number)
    results = {}
    max_error = dict.fromkeys(LIMITS, 0.)
    registry = output.parent / "recipe-registry.json"
    for name in CASES:
        arguments, oracle, q, energies, fixture = workload(name)

        def build(arm):
            return simulation(arguments, backend, registry, arm)

        def cold_native(arm):
            return build(arm).run(return_xarray=False)

        plans, setup, errors, memory = {}, {}, {}, []
        scopes = set()
        pools = {arm: None if cuda is None else cuda.MemoryPool() for arm in ARMS}

        def allocation(arm):
            return nullcontext() if cuda is None else cuda.using_allocator(pools[arm].malloc)

        for arm in ARMS:
            tracemalloc.start()
            with allocation(arm):
                captured, prepare_ms, _ = run_millis(lambda: build(arm).prepare(), cuda)
                initial, first_ms, first_device_ms = run_millis(captured.run, cuda)
                _, host_copy_ms, _ = run_millis(initial.to_xarray, cuda)
            _, host_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            errors[arm] = measure_checks(initial, oracle, q, energies)
            assert initial.provenance["contraction_selected"] == arm
            scopes.add(initial.provenance["recipe_scope"])
            del initial
            memory.append({"host_traced_bytes": host_bytes, "device_reserved_bytes": 0 if cuda is None else pools[arm].total_bytes()})
            setup[arm] = {"prepare_ms": prepare_ms, "first_solve_ms": first_ms, "first_device_ms": first_device_ms,
                          "first_native_to_xarray_ms": host_copy_ms}
            plans[arm] = captured

        def evaluate(arm, scope):
            if scope == "prepared":
                measured = plans[arm].run
            elif scope == "cold_native":
                measured = lambda: cold_native(arm)
            else:
                measured = lambda: plans[arm].run().to_xarray()
            with allocation(arm):
                _, wall_ms, device_ms = run_millis(measured, cuda)
            return wall_ms, device_ms

        paired = {}
        for scope in TIMING_SCOPES:
            for _ in range(3):
                for arm in ARMS:
                    evaluate(arm, scope)
            order = rng.permutation(["AB"] * 8 + ["BA"] * 8).tolist()
            pairs_ms, events = [], []
            for order_key in order:
                raw = {ARMS["AB".index(key)]: evaluate(ARMS["AB".index(key)], scope) for key in order_key}
                pairs_ms.append([raw[arm][0] for arm in ARMS])
                events.append([raw[arm][1] for arm in ARMS])
            paired[scope] = {"pairs_ms": pairs_ms, "gpu_ms": events, "order": order}
        for index, arm in enumerate(ARMS):
            repeat = plans[arm].run()
            for key, error in measure_checks(repeat, oracle, q, energies).items():
                max_error[key] = max(max_error[key], errors[arm][key], error)
            if cuda is not None:
                memory[index]["device_reserved_bytes"] = pools[arm].total_bytes()
        peak = [max(values.values()) for values in memory]
        native_ok = backend == "numpy" or all(np.isfinite(value) for pair in paired["prepared"]["gpu_ms"] for value in pair)
        correct = native_ok and all(error <= LIMITS[key] for key, error in max_error.items())
        assert len(scopes) == 1 and None not in scopes
        results[name] = {"fixture_sha256": fixture, "dispatch_scope": scopes.pop(),
                         "correct": correct, "converged": correct, "warmups": 3,
                         "peak_bytes": peak, "memory": memory, "setup": setup, "scopes": paired, **paired["prepared"]}
        print(f"{name} prepared median A/B {np.median(np.divide(*np.asarray(results[name]['pairs_ms']).T)):.4f}", flush=True)
    write_json(output, {"id": f"{number}-{os.getpid()}", "cases": results, "errors": max_error,
                        "host_process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=("numpy", "cupy"), default="numpy")
    parser.add_argument("--artifact", type=Path, help="Built wheel used in the execution environment")
    parser.add_argument("--worker", type=int, choices=(1, 2), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(json.loads((args.output / "plan.json").read_text()), args.worker, args.output / f"session-{args.worker}.json")
        return
    packet, output = args.packet.resolve(), args.output.resolve()
    if output.is_relative_to(packet):
        raise ValueError("write the benchmark receipts outside the immutable packet")
    policy = packet / "policy/selector.py"
    if hashlib.sha256(policy.read_bytes()).hexdigest() != POLICY_SHA256:
        raise ValueError("benchmark policy differs from the packet revision")
    repository = Path(__file__).resolve().parents[1]
    details = get_backend_info(args.backend)
    git = lambda *command: subprocess.check_output(["git", "-C", str(repository), *command], text=True).strip()
    if git("status", "--porcelain"):
        raise ValueError("freeze a clean source revision before timing")
    revision = git("rev-parse", "HEAD")
    implementation = verify_implementation(repository, args.artifact)
    fixture_hashes = {name: workload(name)[-1] for name in CASES}
    artifact = None if args.artifact is None else hashlib.sha256(args.artifact.read_bytes()).hexdigest()
    plan = {"build": revision, "baseline": ARMS[0], "candidate": ARMS[1], "memory_budget": MEMORY_BUDGET,
            "max_error": LIMITS, "cases": {name: values[-1] for name, values in CASES.items()},
            "fixture_sha256": fixture_hashes, "host": platform.node(), "backend_info": details,
            "installed_code_sha256": implementation,
            "wheel_sha256": artifact, "lock_sha256": hashlib.sha256((repository / "uv.lock").read_bytes()).hexdigest(),
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "threads": {key: os.environ.get(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
            "scope": {"backend": args.backend, "device": f"{platform.node()}/{details.get('device_name', 'cpu')}/{os.getenv('CUDA_VISIBLE_DEVICES', 'default')}",
                      "software": digest({"python": sys.version, "numpy": np.__version__, "backend": details, "platform": platform.platform()}),
                      "precision": "complex128", "solver": "born", "bucket": "signed-tensor-at-q",
                      "observable": "F_crystal", "transfer": "prepared native", "workload_hash": digest(fixture_hashes)}}
    output.mkdir(parents=True)
    write_json(output / "plan.json", plan)
    children = []
    for number in (1, 2):
        start = perf_counter_ns()
        subprocess.run([sys.executable, __file__, str(packet), str(output), "--worker", str(number)], check=True)
        child = json.loads((output / f"session-{number}.json").read_text())
        child["session_wall_ms"] = (perf_counter_ns() - start) / 1e6
        children.append(child)
    if git("rev-parse", "HEAD") != revision or git("status", "--porcelain"):
        raise ValueError("source changed while collecting the timing receipts")
    assert all(child["cases"][name]["fixture_sha256"] == fixture_hashes[name] for child in children for name in CASES)
    scopes = {name: case["dispatch_scope"] for name, case in children[0]["cases"].items()}
    assert scopes == {name: case["dispatch_scope"] for name, case in children[1]["cases"].items()}
    errors = {key: max(child["errors"][key] for child in children) for key in LIMITS}
    valid = all(case["correct"] for child in children for case in child["cases"].values())
    record = {"plan_hash": digest(plan), "scope": plan["scope"], "build": revision, "executed_backend": details["backend"],
              "arms": list(ARMS), "clean": True, "fallbacks": [], "skipped": [], "synchronized": args.backend == "cupy",
              "gpu_events": args.backend == "cupy", "sanity": dict.fromkeys(("finite", "labels", "masks", "coverage", "convergence", "independent", "repeatable"), valid),
              "errors": errors, "sessions": children}
    write_json(output / "record.json", record)
    verdict = subprocess.run([sys.executable, str(policy), str(output / "plan.json"), str(output / "record.json")], capture_output=True, text=True)
    if verdict.returncode not in (0, 2) or not verdict.stdout:
        raise RuntimeError(verdict.stderr or "benchmark policy did not return a decision")
    decision = json.loads(verdict.stdout)
    for child in children:
        for name, case in child["cases"].items():
            incumbent, candidate = case["memory"]
            for memory_type, amount in candidate.items():
                if amount > min(MEMORY_BUDGET, 1.10 * incumbent[memory_type]):
                    decision = {"decision": "retain", "reason": f"{memory_type} limit in {name}"}
    write_json(output / "decision.json", decision)
    registry = output / "recipe-registry.json"
    activation = {"decision": decision["decision"], "registry": str(registry)}
    if decision["decision"] == "promote":
        evidence = {"plan_hash": digest(plan), "record_hash": digest(record), "build": revision}
        try:
            activation["checks"] = activate_contractions(registry, scopes.values(), evidence,
                                                         lambda staged: verify_dispatch(args.backend, staged, scopes))
        except (AssertionError, OSError, ValueError, RuntimeError) as exc:
            write_json(output / "activation.json", dict(activation, status="retained", error=str(exc)))
            raise
        activation["status"] = "activated"
    else:
        activation["status"] = "retained"
        assert not registry.exists()
    write_json(output / "activation.json", activation)
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
