"""Measure and verify public exact Jones choices on independent fixed inputs."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path

import numpy as np

from NRSS_XRD import Beam, Crystal, FiniteDomain, LayeredScattering, ScatteringRegion
from NRSS_XRD.qualification import stable_digest
from NRSS_XRD.qualification_runner import SESSION_SEEDS, paired_order
from NRSS_XRD.qualified_recipes import stage_qualified_recipes
from check_p3ht_dwba import fixture, layer_optics, motif, site_response
from check_layer_fields import data
from cuda_allocation_trace import DeviceTrace
from qualify_cv import Campaign, errors, host_peak_rss


CASES = {
    "dudenko-33-primary": ("primary", 33, 512391),
    "kayunkid-29-holdout": ("held_out", 29, 219437),
    "cancellation-17-sentinel": ("sentinel", 17, 987593),
    "kayunkid-31-regression": ("held_out", 31, 812681),
    "cancellation-19-regression": ("sentinel", 19, 385169),
}
ARMS = ("incident_reuse", "compact")


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _case(packet, case, backend):
    energy, crystal, optics, _, _, stack, _, _ = fixture(packet)
    if case.startswith("kayunkid"):
        crystal = Crystal.from_cif(packet/"reference/mcneill/P3HT_Kayunkid.cif", x_hkl=[1, 0, 0], z_uvw=[0, 0, 1])
        energy = 2476.
        stack, _, _ = layer_optics(packet, energy)
        table = data(packet/"reference/gi/S_anomalous.csv")
        optics = table[np.argmin(abs(table["energy_eV"]-energy))]
    incidence = 1.6 if case.startswith("dudenko") else .83
    beam = Beam.grazing(incidence, "p")
    _, count, seed = CASES[case]
    rng = np.random.default_rng(seed)
    uv = rng.uniform([-.14, .005], [.17, .12], (count, 2))
    uv[:3] = [[0., .0084], [.037, .0096], [0., .0122]]
    rays = np.column_stack((np.sqrt(1-np.sum(uv*uv, axis=1)), uv))
    if case.startswith("cancellation"):
        crystal = Crystal([[0., 0., 0.], [1.e-4, 0., 0.], [2.3e-4, 0., 0.]])
        vectors = np.array([[3.1, .7, 0.], [.2, 6.2, 0.], [0., 0., 5.]])
        values = np.array([1., -2., 1.])*(1+.4j)
    else:
        vectors = crystal.cell_A
        crystal, values, _ = motif(crystal, energy, optics, 8)
    domain = FiniteDomain((24, 1, 1), vectors, origin_A=-10.13*vectors[:, 0])
    location = [.13, -.28, -500.] if case.startswith("dudenko") else [-3.1, 1.2, -420.]
    region = ScatteringRegion.from_crystal("P3HT", crystal, values, domain=domain, origin_A=location)

    def solver(route, *, registry=None, reverse=False, method=backend):
        return LayeredScattering(stack, energy, beam.k_in, rays[::-1] if reverse else rays, backend=method,
                                 recipe=route, recipe_registry=registry), region

    return solver


def _oracle(make, case):
    solver, region = make("direct", method="numpy")
    if case.startswith("cancellation"):
        q = solver.q_lab_Ainv[:, :2].astype(np.longdouble)
        pos, _, _ = region.materialize()
        phase = np.exp(-1j*(q @ pos[:, :2].astype(np.longdouble).T))
        factor = np.tile(np.array([1., -2., 1.], dtype=np.clongdouble)*(1+.4j), 24)
        amplitude = np.asarray(phase @ factor, dtype=np.complex128)
        point = ScatteringRegion("P3HT", [[0., 0., region.origin_A[2]]], [1.])
        return solver, solver.jones(point, return_paths=True)*amplitude[:, None, None, None, None]
    positions, factors, occupancy = region.materialize()
    expanded = ScatteringRegion("P3HT", positions, factors, occupancy=occupancy)
    values = []
    for rays in np.array_split(solver.k_out, 5):
        reference = LayeredScattering(solver.stack, solver.energy_eV, solver.k_in, rays)
        values.append(reference.jones(expanded, return_paths=True))
    return solver, np.concatenate(values)


def _record(sample, reference, paths, rule):
    maxima, signed = {}, {}
    for data in sample:
        metrics, location = errors(reference, data, paths)
        for key, value in metrics.items():
            if maxima.get(key, -1) < value:
                maxima[key], signed[key] = value, location[key]
    failures = [key for key, value in maxima.items() if value > rule[key]]
    return maxima, signed, failures


def science(packet, backend, output, rules):
    output.mkdir()
    rows, calls = [], {}
    for name in CASES:
        make = _case(packet, name, backend)
        reference, expected = _oracle(make, name)
        result = []
        for recipe in ("direct", *ARMS):
            solver, region = make(recipe)
            first, (_, _), stable = Campaign.observe(solver, region, recipe)
            result.append(first)
            calls.setdefault(name, solver.jones_recipe_scope(region, return_paths=True))
            rows.append({
                "case": name, "recipe": recipe, "rays": len(solver.valid), "sites": region.site_count,
                "scope": calls[name], "cancellation_rescues": stable,
                "metrics": _record([first], reference, expected, rules["ceilings"]["exact"]),
            })
        np.savez_compressed(output/f"{name}.npz", expected=expected, observed=result, q_lab=reference.q_lab_Ainv)
    (output/"science.json").write_text(json.dumps({"backend": backend, "roles": CASES, "cases": rows},
                                                  indent=2, allow_nan=False)+"\n")
    failed = [r for r in rows if r["metrics"][-1]]
    print("checked", len(rows), "science arms", len(failed), "failed")
    return not failed


def measure(packet, backend, output, rules, seed):
    output.mkdir()
    makers = {name: _case(packet, name, backend) for name in CASES}
    scopes = {}
    for name, make in makers.items():
        solver, region = make("compact")
        scopes[name] = solver.jones_recipe_scope(region, return_paths=True)
    oracles = {name: _oracle(make, name) for name, make in makers.items()}
    # Guard keys have their own measured eligibility and never share a primary code.
    proof_inputs = {name: stable_digest([oracle.real.tolist(), oracle.imag.tolist()])
                    for name, (_, oracle) in oracles.items()}
    staged = stage_qualified_recipes(
        output/"staged", dict.fromkeys(scopes.values(), "compact"),
        plan_digest=stable_digest(scopes), evidence_digest=stable_digest(proof_inputs),
    )
    os.environ["NRSS_XRD_QUALIFICATION_STAGE"] = str(staged.parent)
    results = {}
    for name, make in makers.items():
        reference, expected = oracles[name]
        baseline, region = make(ARMS[0])
        challenger, _ = make("auto", registry=staged)
        reversed_plan, _ = make("auto", registry=staged, reverse=True)
        Campaign.observe(reversed_plan, region, "direct")
        Campaign.observe(*make("direct"), "direct")
        solvers = (baseline, challenger)
        warm = [[Campaign.observe(p, region, route)[1] for p, route in zip(solvers, ARMS, strict=True)] for _ in range(3)]
        values, pairs = [], []
        for index, order in enumerate(paired_order(seed, name)):
            measured = [None, None]
            for letter in order:
                arm = "AB".index(letter)
                measured[arm] = Campaign.observe(solvers[arm], region, ARMS[arm])
            values.append([observation[0] for observation in measured])
            pairs.append({"id": f"{seed}/{name}/{index}", "order": order, "observed": list(ARMS),
                          "wall_ms": [row[1][0] for row in measured], "event_ms": [row[1][1] for row in measured],
                          "synchronized": backend == "cupy", "cancellation_rescues": [row[2] for row in measured]})
        sample = np.asarray(values)
        metrics, worst, failures = _record(sample.reshape(-1, *expected.shape), reference, expected, rules["ceilings"]["exact"])
        target = output/f"{name}.npz"
        np.savez_compressed(target, observed=sample, expected=expected, q_lab=reference.q_lab_Ainv)
        results[name] = dict(warmups=[3, 3], warm_ms=warm, pairs=pairs, skips=[], failures=failures, fallbacks=[],
                             errors=metrics, signed_errors=worst, output_sha256=_digest(target), scope=scopes[name])
        print(name, backend, "pairs", len(pairs), "failures", failures, flush=True)
    receipt = {"id": f"{backend}-{os.getpid()}-{seed}", "seed": seed, "cases": results,
               "process_peak_rss": host_peak_rss(), "scored_start_epoch": os.stat(staged).st_mtime}
    (output/"session.json").write_text(json.dumps(receipt, indent=2, allow_nan=False)+"\n")


def replay(packet, backend, output, rules, name, registry):
    output.mkdir()
    make = _case(packet, name, backend)
    reference, expected = _oracle(make, name)
    calc, region = make("auto", registry=registry)
    answer, timing, stable = Campaign.observe(calc, region, "compact")
    guard, alternate = make("auto", registry=registry, reverse=True)
    Campaign.observe(guard, alternate, "direct")
    explicit, needle = make("direct", registry=None)
    Campaign.observe(explicit, needle, "direct")
    ordinary, untouched = make("auto")
    Campaign.observe(ordinary, untouched, "direct")
    different = calc.jones(region, return_paths=False)
    assert calc.last_recipe == "direct" and different.shape[-2:] == (2, 2)
    checks, locations, failures = _record([answer], reference, expected, rules["ceilings"]["exact"])
    if failures:
        raise ValueError(f"scientific replay failures {failures}")
    receipt = dict(observed_recipe="compact", case=name,
                   route_reversed="direct", route_no_registry="direct", route_summed="direct",
                   route_explicit="direct", scientific_errors=checks, signed_errors=locations,
                   elapsed=timing, stabilized_regions=stable, registry_sha256=_digest(registry))
    (output/"replay.json").write_text(json.dumps(receipt, indent=2, allow_nan=False)+"\n")


def memory(packet, backend, output, rules, name, arm, library):
    output.mkdir()
    make = _case(packet, name, backend)
    label = ARMS[arm]

    def observe():
        if arm:
            original, region = make(label)
            scope = original.jones_recipe_scope(region, return_paths=True)
            path = stage_qualified_recipes(output/"staged", {scope: label},
                                           plan_digest=stable_digest((name, arm)), evidence_digest=stable_digest(rules))
            os.environ["NRSS_XRD_QUALIFICATION_STAGE"] = str(path.parent)
            solver, region = make("auto", registry=path)
        else:
            solver, region = make(label)
        for _ in range(3):
            Campaign.observe(solver, region, label)

    if backend == "cupy":
        import cupy as cp

        warm, region = make(label)
        Campaign.observe(warm, region, label)
        warm.backend.synchronize()
        del warm, region
        cp.get_default_memory_pool().free_all_blocks()
        with DeviceTrace(library, output/"trace") as trace:
            trace.mark("baseline")
            observe()
            cp.cuda.runtime.deviceSynchronize()
            trace.mark("finished")
        traced = json.loads((output/"trace/peaks.json").read_text())
        total = traced.get("measured_absolute_cuda_total_bytes")
        if total is None and traced["trace_complete_at_markers"]:
            total = traced.get("absolute_cuda_total_bytes")
        found = dict(cuda_live=traced["cupy_live_peak_bytes"],
                     cuda_reserved=traced["pool_reserved_driver_peak_bytes"], cuda_total=total)
    else:
        observe()
        found = {}
    found["host_rss"] = host_peak_rss()
    (output/"memory.json").write_text(json.dumps(dict(case=name, arm=label, backend=backend, peaks=found),
                                                 indent=2, allow_nan=False)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("rules", type=Path)
    p.add_argument("--backend", required=True, choices=("numpy", "cupy"))
    p.add_argument("--seed", type=int, choices=SESSION_SEEDS)
    p.add_argument("--memory-case", choices=CASES)
    p.add_argument("--memory-arm", type=int, choices=(0, 1))
    p.add_argument("--trace-library", type=Path)
    p.add_argument("--replay-case", choices=CASES)
    p.add_argument("--registry", type=Path)
    args = p.parse_args()
    rules = json.loads(args.rules.read_text())
    if args.replay_case:
        replay(args.packet, args.backend, args.output, rules, args.replay_case, args.registry)
    elif args.memory_case:
        memory(args.packet, args.backend, args.output, rules, args.memory_case, args.memory_arm, args.trace_library)
    elif args.seed is None:
        if not science(args.packet, args.backend, args.output, rules):
            raise SystemExit(2)
    else:
        measure(args.packet, args.backend, args.output, rules, args.seed)


if __name__ == "__main__":
    main()
