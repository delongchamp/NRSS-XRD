"""Frozen installed finite-workflow timing, memory and dispatch replay."""

import argparse
from dataclasses import replace as with_fields
import json
import os
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from NRSS_XRD.backends import resolve_backend
from NRSS_XRD.qualification import stable_digest
from NRSS_XRD.qualification_runner import FrozenCampaign, SESSION_SEEDS, SP2_FAMILIES, paired_order
from NRSS_XRD.qualified_recipes import stage_qualified_recipes
from cuda_allocation_trace import DeviceTrace
from cuda_budget_device import compute_residency, device_memory, trace_charge
from qualification_cases import comparison
from qualify_cv import host_peak_rss


FAMILIES = ("B", "M", "R", "H", "I", "W", "O1", "O2", "O3", "ET", *SP2_FAMILIES)
ROLES = ("primary", "held_out", "sentinel")


def cases(family, backend, packet, cuda_tuning=None, hardening=None, variant=None, pole_widths=None, sp2=None):
    if family in SP2_FAMILIES:
        if sp2 is None:
            raise ValueError("SP2 workloads require the verified SP2 input packet")
        from qualification_sp2_cases import comparisons

        return comparisons(family, backend, packet, sp2, tuning=cuda_tuning)
    return {f"{family}-{role}": comparison(family, backend, packet, index, cuda_tuning=cuda_tuning,
                                          hardening=hardening, variant=variant, pole_widths=pole_widths,
                                          spin_order=81 if sp2 is not None else None)
            for index, role in enumerate(ROLES)}


def put(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def measure(case, medium, name, registry=None):
    medium.synchronize()
    xp = medium.xp
    events = (xp.cuda.Event(), xp.cuda.Event()) if medium.name == "cupy" else None
    if events:
        events[0].record()
    start = perf_counter()
    result = case.run(name) if registry is None else case.automatic(registry)
    if events:
        events[1].record()
    medium.synchronize()
    wall = (perf_counter()-start)*1000
    event = None if events is None else xp.cuda.get_elapsed_time(*events)
    return result, wall, event


def audit(observed, reference, channels, *, harmonic, preserve=0, power_axes=None, signed_paths=None):
    seen, _, diagnostic = observed
    if seen.shape != reference.shape or seen.dtype != reference.dtype:
        raise ValueError("output shape or dtype changed")
    if power_axes is not None and (len(power_axes) != reference.ndim or power_axes.count("ray") != 1):
        raise ValueError("inconsistent ordered physical axes")
    active = np.isfinite(reference)
    np.testing.assert_array_equal(np.isfinite(seen), active)
    np.testing.assert_array_equal(seen[~active], reference[~active])
    scores = {}
    locations = {}

    def measure_error(name, residual, scale, subset=True):
        ratio = np.where(subset, abs(residual)/np.where(scale > 0, scale, 1.), 0.)
        if np.any(subset & (scale == 0) & (residual != 0)):
            raise ValueError(f"nonzero value in an exactly dark {name} channel")
        index = np.unravel_index(np.argmax(ratio), ratio.shape)
        scores[name] = float(ratio[index])
        locations[name] = dict(index=list(map(int, index)), real=float(np.real(residual[index])),
                               imaginary=float(np.imag(residual[index])))

    x, y = np.where(active, seen, 0.), np.where(active, reference, 0.)
    reduce = ((power_axes.index("ray"),) if power_axes is not None
              else tuple(range(preserve, reference.ndim-2)))

    def signed_error(key, expected, ray):
        value = diagnostic[key]
        if value.shape != expected.shape or value.dtype != expected.dtype:
            raise ValueError(f"changed shape or dtype of {key}")
        visible = np.isfinite(expected)
        np.testing.assert_array_equal(np.isfinite(value), visible)
        np.testing.assert_array_equal(value[~visible], expected[~visible])
        left, right = np.where(visible, value, 0.), np.where(visible, expected, 0.)
        measure_error("amplitude_scaled", left-right, abs(right).max(axis=ray, keepdims=True))
        locations["amplitude_scaled"]["observable"] = key

    if reference.dtype.kind == "c":
        measure_error("amplitude_scaled", x-y, abs(y).max(axis=reduce, keepdims=True))
        x, y = abs(x)**2, abs(y)**2
    elif channels is not None:
        signed_error("J_sp_mean", channels, (-3,-2,-1) if power_axes is not None else reduce)
        if signed_paths is not None:
            jones, where = scores["amplitude_scaled"], locations["amplitude_scaled"]
            signed_error("signed_paths", signed_paths, (-5,-4,-3))
            if jones > scores["amplitude_scaled"]:
                scores["amplitude_scaled"], locations["amplitude_scaled"] = jones, where
    residual = x-y
    peak = abs(y).max(axis=reduce, keepdims=True)
    weak = active & (abs(y) <= 1e-7*peak)
    measure_error("power_peak", residual, peak)
    measure_error("weak_scaled", residual, peak, weak)
    measure_error("weak_absolute_e2", residual, np.array(1.), weak)
    measure_error("resolved_relative", residual, abs(y), active & ~weak)
    measure_error("integrated_relative", residual.sum(axis=reduce), abs(y.sum(axis=reduce)))
    if harmonic:
        if seen.dtype.kind != "f":
            raise ValueError("fixed-geometry roll averaging must return real projected powers")
        scores.update(same_interpolant_power_peak=scores["power_peak"], imaginary_peak=diagnostic["imaginary_peak"])
    return scores, locations


def run_session(args, campaign, plan, comparisons):
    output = args.output
    backend = plan["backend"]
    medium = resolve_backend(backend)
    entries = {case.scope: case.names[1] for case in comparisons.values()}
    stage = stage_recipes(output,plan,campaign,entries)
    os.environ["NRSS_XRD_QUALIFICATION_STAGE"] = str(stage.parent)
    receipt = {"id": f"{backend}-{os.getpid()}-{args.seed}", "seed": args.seed, "cases": {}}
    namespace = f"{backend}/{plan['family']}/{plan['scope']}/{plan['point_id']}/" if "point_id" in plan else ""
    for name, case in comparisons.items():
        expected = case.oracle()
        channels = None if case.channels is None else case.channels()
        paths = None if case.signed_paths is None else case.signed_paths()
        power_axes = case.context.get("role_descriptor", {}).get("power_axes")
        if case.prepare is not None:
            case.prepare()
        raw, signed, errors, fallbacks = [], {}, {}, []
        pairs = []
        samples = {"expected": expected}
        workflow_details = {}
        outputs = output/f"{name}.npz"
        with ZipFile(outputs, "x", compression=ZIP_DEFLATED):
            pass
        if channels is not None:
            samples["expected_J"] = channels
        if paths is not None:
            samples["expected_paths"] = paths
        for index, order in enumerate(("AB", "BA", "AB", *paired_order(args.seed, name)), start=-3):
            ordered = [None, None]
            imaginary = [None, None]
            current_arrays = {}
            for arm in (0, 1) if order == "AB" else (1, 0):
                current = measure(case, medium, case.names[arm], stage if arm else None)
                signal, actual, diagnostics = current[0]
                if case.science_check is not None:
                    case.science_check(current[0])
                if actual != case.names[arm]:
                    fallbacks.append([index, case.names[arm], actual])
                if index == 0:
                    samples[f"observed_arm_{arm}"] = signal
                    if plan["family"] in {"I", "W", "O1", "O2", "O3", "ET"}:
                        workflow_details[case.names[arm]] = {
                            key: value for key, value in diagnostics.items() if key != "response"
                        }
                    if channels is not None:
                        samples[f"observed_J_arm_{arm}"] = diagnostics["J_sp_mean"]
                metrics, locations = audit(current[0], expected, channels, harmonic=plan["harmonic"],
                                           preserve=2 if plan["family"].startswith("O") else 0,
                                           power_axes=power_axes, signed_paths=paths)
                for metric, value in metrics.items():
                    if value >= errors.get(metric, -1.):
                        errors[metric] = value
                        signed[metric] = dict(locations.get(metric, {}), pair=index, arm=arm)
                ordered[arm] = [actual, current[1], current[2]]
                if plan["harmonic"]:
                    imaginary[arm] = diagnostics["imaginary_peak"]
                current_arrays[f"pair_{index:02d}_arm_{arm}"] = np.array(signal, copy=True)
                if channels is not None:
                    current_arrays[f"pair_{index:02d}_jones_{arm}"] = np.array(diagnostics["J_sp_mean"], copy=True)
                if paths is not None:
                    current_arrays[f"pair_{index:02d}_paths_{arm}"] = np.array(diagnostics["signed_paths"], copy=True)
            if index >= 0:
                with ZipFile(outputs, "a", compression=ZIP_DEFLATED) as arrays:
                    for key, array in current_arrays.items():
                        with arrays.open(key+".npy", "w") as stream:
                            np.save(stream, array, allow_pickle=False)
                pairs.append(dict(id=f"{namespace}{args.seed}/{name}/{index}", order=order,
                                  observed=[item[0] for item in ordered], wall_ms=[item[1] for item in ordered],
                                  event_ms=[item[2] for item in ordered], synchronized=backend == "cupy",
                                  imaginary_peak=imaginary))
                raw.append([item[1] for item in ordered])
        if case.amplitude_audit is not None:
            errors["amplitude_scaled"], signed["amplitude_scaled"] = case.amplitude_audit()
        with ZipFile(outputs, "a", compression=ZIP_DEFLATED) as arrays:
            for key, array in samples.items():
                with arrays.open(key+".npy", "w") as stream:
                    np.save(stream, array, allow_pickle=False)
        receipt["cases"][name] = dict(warmups=[3, 3], pairs=pairs, skips=[], failures=[],
                                       fallbacks=fallbacks, errors=errors, signed_errors=signed,
                                       workflow_details=workflow_details)
        if plan["family"] in SP2_FAMILIES:
            receipt["cases"][name]["role_sha256"] = case.context["role_sha256"]
        print(name, backend, "public median ms", np.median(raw, axis=0), errors, flush=True)
    put(output/"session.json", receipt)


def stage_recipes(output, plan, campaign, entries):
    provisional = plan.get("cuda_provisional_envelope")
    envelopes = {scope: provisional for scope in entries} if provisional else None
    return stage_qualified_recipes(output/"staged",entries,plan_digest=stable_digest(plan),
                                   evidence_digest=campaign.identity,cuda_memory=envelopes)


def memory(args, campaign, plan, case, initial=None, before_processes=None):
    backend = plan["backend"]
    medium = resolve_backend(backend)
    label = case.names[args.arm]
    registry = None
    if args.arm:
        registry = stage_recipes(args.output,plan,campaign,{case.scope: label})
        os.environ["NRSS_XRD_QUALIFICATION_STAGE"] = str(registry.parent)

    def observe():
        result, _, _ = measure(case, medium, label, registry)
        return result[1]

    actual = [] if initial is not None else [observe()]
    values = {}
    accounting = None
    measurement_issue = None
    if backend == "cupy":
        cp = medium.xp
        cp.get_default_memory_pool().free_all_blocks()
        with DeviceTrace(args.trace_library, args.output/"trace") as trace:
            trace.mark("baseline")
            if case.prepare is not None:
                case.prepare()
                trace.mark("dispatch")
            actual.extend(observe() for _ in range(4 if initial is not None else 3))
            trace.mark("completed")
        peaks = json.loads((args.output/"trace/peaks.json").read_text())
        total = peaks.get("measured_absolute_cuda_total_bytes")
        if total is None and peaks["trace_complete_at_markers"]:
            total = peaks.get("absolute_cuda_total_bytes")
        values.update(cuda_live=peaks["cupy_live_peak_bytes"], cuda_reserved=peaks["pool_reserved_driver_peak_bytes"],
                      cuda_total=total)
        if initial is not None:
            uuid = plan["cuda_memory_budget"]["device_uuid"]
            try:
                charged = trace_charge(peaks, initial, device_memory(uuid))
                after_processes = compute_residency(uuid)
                additions = after_processes.keys()-before_processes.keys()
                if (any(after_processes.get(pid) != resident for pid, resident in before_processes.items())
                        or len(additions) != 1):
                    raise ValueError("Unstable CUDA process residency during isolated peak measurement")
                values["cuda_total"] = charged["cuda_total"]
                # NVML reports the host PID while CUPTI uses the namespace of this worker.
                accounting = dict(charged["accounting"],device_uuid=uuid,
                                  initial_compute_residency_mib=before_processes,final_compute_residency_mib=after_processes,
                                  nvml_process_id=next(iter(additions)))
            except ValueError as error:
                values["cuda_total"] = None
                measurement_issue = str(error)
    values["host_rss"] = host_peak_rss()
    receipt = dict(case=args.case,backend=backend,arm=label,observed=actual,peaks=values,process=os.getpid())
    if initial is not None:
        receipt.update(cuda_accounting=accounting,cuda_measurement_issue=measurement_issue)
    put(args.output/"memory.json",receipt)


def replay(args, plan, case, policy):
    limits = dict(policy["ceilings"][plan["contract"]])
    if plan["harmonic"]:
        limits.update(policy["harmonic_identity"])
    expected = case.oracle()
    channels = None if case.channels is None else case.channels()
    paths = None if case.signed_paths is None else case.signed_paths()
    power_axes = case.context.get("role_descriptor", {}).get("power_axes")
    result = case.automatic(args.registry)
    if case.science_check is not None:
        case.science_check(result)
    metrics, signed = audit(result, expected, channels, harmonic=plan["harmonic"],
                            preserve=2 if plan["family"].startswith("O") else 0,
                            power_axes=power_axes, signed_paths=paths)
    if case.amplitude_audit is not None:
        metrics["amplitude_scaled"], signed["amplitude_scaled"] = case.amplitude_audit()
    different = case.automatic(args.registry, True)
    explicit = case.run(case.names[0])
    no_proof = case.automatic(None)
    expected_recipe = case.names[0] if args.retained else case.names[1]
    assert result[1] == expected_recipe and different[1] == explicit[1] == no_proof[1] == case.names[0]
    if metrics.keys() != limits.keys() or not all(0 <= value <= limits[key] for key, value in metrics.items()):
        raise ValueError(f"installed {expected_recipe} readback exceeded the scientific gates")
    counters = result[2].get("executed_group_tiles") if isinstance(result[2], dict) else None
    fallback = {}
    if "cuda_memory_budget" in plan and not args.retained:
        fallback = verify_cuda_fallback(case, args.registry, plan, explicit, expected, channels,
                                        limits, args.fallback_pool_limit, power_axes=power_axes, paths=paths)
    put(args.output/"replay.json", dict(observed_recipe=result[1], reversed_or_shifted_route=different[1],
                                        executed=result[1], shifted_or_changed_scope=different[1],
                                        explicit_route=explicit[1], no_registry=no_proof[1],
                                        executed_group_tiles=counters, scientific_errors=metrics, signed_errors=signed,
                                        preparation=result[2].get("preparation"), retained=args.retained,
                                        **({"physical_inputs_sha256": case.context["physical_inputs_sha256"],
                                            "role_sha256": case.context["role_sha256"]}
                                           if plan["family"] in SP2_FAMILIES else {}),
                                        **fallback))


def verify_cuda_fallback(case, registry, plan, incumbent, expected, channels, limits, pool_limit, *,
                         power_axes=None, paths=None):
    from unittest.mock import patch

    import cupy as cp
    from NRSS_XRD import layered_scan, pixel_integral

    before = registry.read_bytes()
    active = json.loads(before)["active"][plan["scope"]]
    proof = registry.parent/f"proof-{active['proof']}.json"
    threshold = json.loads(proof.read_bytes())["cuda_memory"]["required_free_bytes"]
    pool = cp.get_default_memory_pool()
    original = cp.cuda.runtime.memGetInfo
    _, capacity = original()
    with patch.object(cp.cuda.runtime,"memGetInfo",return_value=(threshold-1,capacity)) as available:
        low = case.automatic(registry)
    assert available.called
    outputs = {"below_threshold": low}
    verified = {}

    def assess(output, reference, angles, signed):
        if case.science_check is not None:
            case.science_check(output)
        scores, locations = audit(output, reference, angles, harmonic=plan["harmonic"],
                                 preserve=2 if plan["family"].startswith("O") else 0,
                                 power_axes=power_axes, signed_paths=signed)
        if not all(0 <= value <= limits[key] for key, value in scores.items()):
            raise ValueError(f"automatic replay exceeded the numerical gates: {scores}")
        return dict(errors=scores, locations=locations)

    at_and_above = []
    for free in (threshold, threshold+1):
        reads = iter([(free, capacity)])
        with patch.object(cp.cuda.runtime, "memGetInfo", side_effect=lambda: next(reads, None) or original()):
            eligible = case.automatic(registry)
        assert eligible[1] == case.names[1]
        verified[f"eligible_{free}"] = assess(eligible, expected, channels, paths)
        at_and_above.append(eligible[1])
    original_props = cp.cuda.runtime.getDeviceProperties
    wrong_props = original_props(cp.cuda.Device().id) | {"uuid": bytes(16)}
    with patch.object(cp.cuda.runtime, "getDeviceProperties", return_value=wrong_props):
        wrong = case.automatic(registry)
    outputs["wrong_device"] = wrong
    remaining_failure = iter([True])

    def query():
        if next(remaining_failure, False):
            raise OSError("simulated failed CUDA memory query")
        return original()

    with patch.object(cp.cuda.runtime, "memGetInfo", side_effect=query) as unavailable:
        outputs["query_failed"] = case.automatic(registry)
    assert unavailable.called
    if pool_limit is not None:
        cp.cuda.get_current_stream().synchronize()
        pool.free_all_blocks()
        prior_limit = pool.get_limit()
        pool.set_limit(size=pool_limit)
        try:
            receiver = layered_scan if plan["family"] == "W" else pixel_integral
            with patch.object(receiver, "cuda_allocation_failure", wraps=receiver.cuda_allocation_failure) as oom:
                capped = case.automatic(registry)
            assert oom.call_count == 1 and isinstance(oom.call_args.args[1], cp.cuda.memory.OutOfMemoryError)
        finally:
            pool.set_limit(size=prior_limit)
        outputs["constrained_pool"] = capped
    incumbent_jones = incumbent[2]["J_sp_mean"] if channels is not None else None
    incumbent_paths = incumbent[2]["signed_paths"] if paths is not None else None
    for name, output in outputs.items():
        assert output[1] == incumbent[1]
        verified[name] = dict(oracle=assess(output, expected, channels, paths),
                              incumbent=assess(output, incumbent[0], incumbent_jones, incumbent_paths),
                              bitwise_equal=bool(np.array_equal(output[0], incumbent[0], equal_nan=True)))
    assert registry.read_bytes() == before
    return dict(cuda_fallback=dict(required_free_bytes=threshold,below_threshold_bytes=threshold-1,
                ineligible_route=low[1], wrong_device_route=wrong[1], at_threshold_bytes=threshold,
                above_threshold_bytes=threshold+1, at_and_above_routes=at_and_above,
                real_pool_oom_route=outputs["constrained_pool"][1] if pool_limit is not None else None,
                pool_limit_bytes=pool_limit,
                scientific_readbacks=verified, registry_bytes_preserved=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--point")
    parser.add_argument("--seed", type=int, choices=SESSION_SEEDS)
    parser.add_argument("--case")
    parser.add_argument("--arm", type=int, choices=(0, 1))
    parser.add_argument("--trace-library", type=Path)
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--retained", action="store_true")
    parser.add_argument("--fallback-pool-limit", type=int)
    args = parser.parse_args()
    campaign = FrozenCampaign(args.manifest)
    plan = campaign.plan["workflows"][args.point or args.family]
    if plan["family"] != args.family:
        raise ValueError("point does not belong to the requested family")
    budget = plan.get("cuda_memory_budget")
    uuid = budget["device_uuid"] if budget and args.arm is not None else None
    before_processes = compute_residency(uuid) if uuid else None
    initial = device_memory(uuid) if uuid else None
    hardening = campaign.plan.get("hardening")
    recipe_cases = cases(args.family, plan["backend"], Path(campaign.plan["data"]), cuda_tuning=plan.get("cuda_tuning"),
                         hardening=None if hardening is None else Path(hardening), variant=plan.get("variant"),
                         pole_widths=plan.get("pole_widths"), sp2=campaign.plan.get("sp2"))
    if "guard_for" in plan:
        recipe_cases = {name: with_fields(case, names=("compact", case.names[1])) for name, case in recipe_cases.items()}
    for name, case in recipe_cases.items():
        if plan["point_scopes"][name] != case.scope or (plan["baseline"], plan["candidate"]) != case.names:
            raise ValueError(f"physical input or recipe definitions changed for {name}")
        if args.family in SP2_FAMILIES and (case.context["physical_inputs_sha256"] != plan["physical_inputs_sha256"]
                or case.context["role_sha256"] != plan["role_digests"][name]):
            raise ValueError(f"resolved scientific inputs changed for {name}")
    if "cw_case_sha256" in plan:
        from export_sp2_windows import input_hash

        if plan["cw_inputs_sha256"] != input_hash(Path(campaign.plan["sp2"])):
            raise ValueError("window inventory changed since qualification freeze")
    args.output.mkdir()
    if args.seed:
        ordered_cases = {name: recipe_cases[name] for name in plan.get("ordered_cases", plan["cases"])}
        run_session(args, campaign, plan, ordered_cases)
    elif args.registry or args.retained:
        policy = json.loads((Path(campaign.plan["fc"])/"inputs/cv/policy/gates.json").read_text())
        replay(args, plan, recipe_cases[args.case], policy)
    else:
        memory(args, campaign, plan, recipe_cases[args.case], initial, before_processes)


if __name__ == "__main__":
    main()
