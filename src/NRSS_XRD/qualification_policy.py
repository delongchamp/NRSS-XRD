"""Numerical adjudication of independently checked exact and sampled races."""

import csv
from hashlib import sha256
import json
import random
from math import isfinite
from statistics import median

from .cuda_memory import validate_cuda_budget, validate_cuda_envelope
from .qualification import stable_digest
from .qualified_recipes import _valid_digest
from .qualification_runner import FAMILIES, SESSION_SEEDS, SP2_FAMILIES, validate_sessions


def paired_statistics(wall_ms):
    """Return median speed ratio and its paired lower bootstrap bound."""
    ratios = [_positive(pair[0])/_positive(pair[1]) for pair in wall_ms]
    if len(ratios) != 16:
        raise ValueError("exactly sixteen measured pairs are required")
    rng = random.Random(3370)
    distribution = sorted(median(rng.choices(ratios, k=16)) for _ in range(3000))
    return median(ratios), distribution[74]


def _positive(value):
    if type(value) not in (int, float) or not isfinite(value) or value <= 0:
        raise ValueError("a positive finite measurement is required")
    return value


def score_scope(plan, record, rules):
    """Apply the frozen timing, peak memory and every-channel error gates."""
    try:
        return {"decision": "numeric_pass", "stats": _score(plan, record, rules)}
    except (ArithmeticError, KeyError, IndexError, TypeError, ValueError) as exc:
        return {"decision": "retain", "reason": str(exc)}


def adjudicate_scope(plan, record, rules):
    """Evaluate each gate for a completed race, including measured losses."""
    gates, reasons, stats = {}, {}, []
    for gate in ("identity", "execution", "science", "memory", "timing"):
        try:
            result = _score(plan, record, rules, only=gate)
            gates[gate] = True
            if gate == "timing":
                stats = result
        except (ArithmeticError, KeyError, IndexError, TypeError, ValueError) as exc:
            gates[gate] = False
            reasons[gate] = str(exc)
    return dict(decision="numeric_pass" if all(gates.values()) else "retain",
                gates=gates, reasons=reasons, stats=stats)


def measured_cuda_envelope(plan, record):
    """Bound cold and incremental demand across all scored primary sessions."""
    primary, = (name for name, role in plan["cases"].items() if role == "primary")
    cases = [session["cases"][primary] for session in record["sessions"]]
    budget = plan["cuda_memory_budget"]
    envelope = dict(budget=budget, tuning=plan["cuda_tuning"],
                    peak_bytes=max(case["peaks"]["cuda_total"][1] for case in cases),
                    required_free_bytes=max(1, *(case["cuda_accounting"][1]["measured_peak_increment_bytes"]
                                                for case in cases)))
    if budget["format"] == "cuda-initial-free-v2":
        envelope["family"] = plan["family"]
    validate_cuda_envelope(envelope)
    return envelope


def _score(plan, record, rules, *, only=None):
    def checking(gate):
        return only is None or only == gate

    backend, roles = plan["backend"], plan["cases"]
    ordered = plan.get("ordered_cases", list(roles))
    if checking("identity"):
        _check_identity(plan, record, rules, ordered)
    if checking("execution"):
        _check_execution(plan, record, rules, ordered)
    if checking("memory"):
        caps, categories, budget = _memory_limits(plan)
    limits = dict(rules["ceilings"][plan["contract"]])
    if plan["harmonic"]:
        limits.update(rules["harmonic_identity"])
    summary = []
    for session in record["sessions"]:
        for name, case in session["cases"].items():
            if checking("memory"):
                if set(case["peaks"]) != categories:
                    raise ValueError(f"{name} memory evidence changed")
                for category, values in case["peaks"].items():
                    if len(values) != 2 or any(type(value) is not int for value in values):
                        raise ValueError(f"{name} missing integer {category} peaks")
                    base, candidate = map(_positive, values)
                    relative = budget is None or category == "host_rss"
                    if (max(base, candidate) > _positive(caps[category])
                            or (relative and candidate > rules["peak_byte_ratio_max"]*base)):
                        raise ValueError(f"{name} exceeded {category} ceiling")
                if budget is not None:
                    for arm, (total, entry) in enumerate(zip(case["peaks"]["cuda_total"], case["cuda_accounting"], strict=True)):
                        if not case["peaks"]["cuda_live"][arm] <= case["peaks"]["cuda_reserved"][arm] <= total:
                            raise ValueError("invalid CUDA memory high-water hierarchy")
                        _cuda_accounting(total, entry, budget)
                        if budget["format"] == "cuda-initial-free-v2":
                            _validate_peak_trace(case, arm, entry, record["cuda_peak_traces"])
            if checking("science"):
                errors = case["errors"]
                if errors.keys() != limits.keys():
                    raise ValueError(f"{name} lacks a mandatory error channel")
                if any(type(e) not in (int, float) or not isfinite(e) or e < 0 or e > limits[k] for k, e in errors.items()):
                    raise ValueError(f"{name} exceeded the scientific error limits")
            if checking("timing"):
                ratio, lower = paired_statistics([item["wall_ms"] for item in case["pairs"]])
                role = roles[name]
                if lower < rules["all_lower_min"]:
                    raise ValueError(f"{name} lower bound falls below the retention floor")
                if role == "primary" and (ratio < rules["primary_median_min"] or lower <= rules["primary_lower_strict"]):
                    raise ValueError(f"{name} primary speed margin is insufficient")
                if role == "held_out" and ratio < rules["held_out_median_min"]:
                    raise ValueError(f"{name} held-out speed regressed")
                summary.append({"session": session["id"], "case": name, "median": ratio, "lower": lower})
    if checking("memory") and budget is not None and budget["format"] == "cuda-initial-free-v2":
        envelope = measured_cuda_envelope(plan, record)
        if record["cuda_memory_envelope"] != envelope:
            raise ValueError("the certified envelope differs from measured primary peaks")
    return summary


def _check_identity(plan, record, rules, ordered):
    if (plan["family"] not in FAMILIES or plan["order_seeds"] != list(SESSION_SEEDS)
            or not plan["scope"] or record["scope"] != plan["scope"]):
        raise ValueError("workload family, seeds or scope differ")
    if plan["policy"] != stable_digest(rules) or record["plan"] != stable_digest(plan):
        raise ValueError("frozen policy or plan changed")
    backend = plan["backend"]
    if (backend not in ("numpy", "cupy") or record["executed_backend"] != backend
            or plan["precision"] != rules["precision"]):
        raise ValueError("runtime backend or precision changed")
    if plan["contract"] not in ("exact", "sampled") or type(plan["harmonic"]) is not bool:
        raise ValueError("invalid measurement contract")
    if plan["explicit_sampling"] is not (plan["contract"] == "sampled"):
        raise ValueError("sampled selection needs explicit opt-in")
    for name in ("build", "runtime", "workload", "boundary", "baseline", "candidate"):
        if not plan[name] or record[name] != plan[name]:
            raise ValueError(f"the recorded {name} differs from the plan")
    if plan["baseline"] == plan["candidate"]:
        raise ValueError("identify two distinct competitors")
    roles = plan["cases"]
    if (len(ordered) != 3 or len(roles) != 3 or set(ordered) != set(roles)
            or set(roles.values()) != {"primary", "held_out", "sentinel"}):
        raise ValueError("the frozen role order changed")
    if "physical_inputs_sha256" in plan and (not _valid_digest(plan["physical_inputs_sha256"])
            or plan["physical_inputs_sha256"] != record["physical_inputs_sha256"]):
        raise ValueError("physical input digest changed")
    if plan["family"] in SP2_FAMILIES:
        descriptor = plan["physical_descriptor"]
        role_digests = {name: stable_digest(value) for name, value in descriptor["roles"].items()}
        if (descriptor["family"] != plan["family"] or descriptor["ordered_roles"] != ordered
                or set(role_digests) != set(ordered) or len(set(role_digests.values())) != len(ordered)
                or stable_digest(descriptor) != plan["physical_inputs_sha256"]
                or role_digests != plan["role_digests"]):
            raise ValueError("SP2 physical inputs or ordered role hashes changed")
        for session in record["sessions"]:
            if {name: case["role_sha256"] for name, case in session["cases"].items()} != role_digests:
                raise ValueError("SP2 measured role digest changed")
        if plan["family"].startswith("C"):
            for key in ("cw_descriptor_sha256", "cw_inputs_sha256"):
                if not _valid_digest(plan[key]) or plan[key] != record[key]:
                    raise ValueError("statistical window input source changed")
            if not plan["cw_case_sha256"] == record["cw_case_sha256"] == role_digests:
                raise ValueError("statistical window case sources changed")


def _check_execution(plan, record, rules, ordered):
    backend, roles = plan["backend"], plan["cases"]
    namespace = f"{backend}/{plan['family']}/{plan['scope']}/{plan['point_id']}/" if "point_id" in plan else ""
    validate_sessions(record["sessions"], [dict(id=k, role=roles[k]) for k in ordered], backend, namespace,
                      check_peaks=False)
    session_ids = [session["id"] for session in record["sessions"]]
    if len(set(session_ids)) != len(session_ids) or not all(isinstance(x, str) and x.strip() for x in session_ids):
        raise ValueError("two distinct session process identities are required")
    for session in record["sessions"]:
        for name, case in session["cases"].items():
            if any(case[k] != [] for k in ("skips", "failures", "fallbacks")):
                raise ValueError(f"{name} did not execute both routes")
            for pair in case["pairs"]:
                if pair["observed"] != [plan["baseline"], plan["candidate"]] or len(pair["wall_ms"]) != 2:
                    raise ValueError(f"{name} did not time the planned recipes")
                if backend == "cupy":
                    if pair["synchronized"] is not True or len(pair["event_ms"]) != 2:
                        raise ValueError(f"{name} lacks synchronized CUDA events")
                    for measure in pair["event_ms"]:
                        _positive(measure)


def _memory_limits(plan):
    backend = plan["backend"]
    caps = plan["memory_cap"]
    categories = {"host_rss"} if backend == "numpy" else {"host_rss", "cuda_live", "cuda_reserved", "cuda_total"}
    if set(caps) != categories:
        raise ValueError("memory cap categories changed")
    budget = plan.get("cuda_memory_budget")
    if backend == "numpy" and caps["host_rss"] != 2*2**30:
        raise ValueError("CPU host limit changed")
    if budget is not None:
        limit = validate_cuda_budget(budget)
        if backend != "cupy" or caps["host_rss"] != 2*2**30 or any(caps[k] != limit for k in categories-{"host_rss"}):
            raise ValueError("device caps differ from the frozen CUDA budget")
        provisional = plan["cuda_provisional_envelope"]
        validate_cuda_envelope(provisional)
        if (provisional["budget"] != budget or provisional["tuning"] != plan["cuda_tuning"]
                or provisional["peak_bytes"] != limit or provisional["required_free_bytes"] != limit):
            raise ValueError("provisional tuning differs from the frozen CUDA memory contract")
        if budget["format"] == "cuda-initial-free-v2" and provisional["family"] != plan["family"]:
            raise ValueError("CUDA admission is bound to the exact workflow family")
    return caps, categories, budget


def _cuda_accounting(total, entry, budget):
    prior, current = entry["initial_compute_residency_mib"], entry["final_compute_residency_mib"]
    if (any(type(value) is not int or value < 0 for frame in (prior, current) for value in frame.values())
            or any(current.get(pid) != resident for pid, resident in prior.items())
            or len(current.keys()-prior.keys()) != 1):
        raise ValueError("CUDA process residency did not remain stable")
    initial, final = entry["initial"], entry["final"]
    for frame in (initial, final):
        if (frame["total"] != budget["device_total_bytes"]
                or frame["reserved"] != budget["driver_reserved_bytes"]
                or any(type(frame[key]) is not int or frame[key] < 0 for key in ("used","free"))
                or frame["used"]+frame["reserved"]+frame["free"] != frame["total"]):
            raise ValueError("invalid CUDA accounting frame")
    exclusive = entry["preexisting_subtracted_bytes"]
    peak = entry["device_peak_bytes"]
    before = entry["execution_baseline_bytes"]
    after = entry["completed_device_used_bytes"]
    method = entry["measurement_method"]
    counts = [entry[key] for key in ("lifetime_allocations","lifetime_releases","physical_samples")]
    if (method not in ("pool-allocation-snapshots","reconciled-lifetimes","retained-device-growth")
            or any(type(count) is not int or count < 0 for count in counts) or counts[2] < 2
            or (method != "reconciled-lifetimes" and (counts[0] == 0 or counts[1] != 0))
            or (method == "retained-device-growth" and peak != after)):
        raise ValueError("invalid CUDA lifetime measurement")
    if (entry["device_uuid"] != budget["device_uuid"] or exclusive != initial["used"]
            or not exclusive <= min(before, after) <= max(before, after) <= peak <= initial["total"]-initial["reserved"]
            or final["used"] < exclusive or abs(final["used"]-after) > 2**20
            or total != peak-exclusive or entry["measured_peak_increment_bytes"] != peak-before):
        raise ValueError("CUDA peak does not reconcile with the pre-existing residency and execution baseline")


def _validate_peak_trace(case, arm, accounting, traces):
    receipt = case["cuda_peak_source"][arm]
    if (receipt["mode"] != "shared_dedicated_attempt"
            or not all(_valid_digest(receipt[k]) for k in ("receipt", "peaks_sha256", "device_sha256"))):
        raise ValueError("CUDA trace source lacks its dedicated receipt")
    evidence = traces[receipt["receipt"]]
    trace = evidence["trace"]
    resident = accounting["final_compute_residency_mib"].keys()-accounting["initial_compute_residency_mib"].keys()
    if (evidence["evidence"] != receipt or resident != {accounting["nvml_process_id"]}
            or type(evidence["process"]) is not int or evidence["process"] <= 0):
        raise ValueError("CUDA trace process identity changed")
    if trace["invalid_or_dropped"] or trace["pool_hook_errors"]:
        raise ValueError("CUDA trace dropped or rejected allocation events")
    csv_text = evidence["device_csv"]
    if (sha256(csv_text.encode()).hexdigest() != receipt["device_sha256"]
            or sha256((json.dumps(trace, sort_keys=True, indent=2)+"\n").encode()).hexdigest() != receipt["peaks_sha256"]):
        raise ValueError("CUDA trace bytes differ from the dedicated attempt")
    _device_lifetimes(csv_text, evidence["process"], trace)
    measurements = trace["measurements"]
    snapshots = [measurements["baseline"]["device_used_bytes"],
                 *[r["device_used_bytes"] for r in trace["device_usage_after_pool_allocations"]],
                 measurements["completed"]["device_used_bytes"]]
    events = trace["device_lifetimes_after_baseline"]
    allocate = sum(r[0] == 1 for r in events)
    release = sum(r[0] == 2 for r in events)
    if ((allocate, release, len(snapshots)) != tuple(accounting[key] for key in (
                "lifetime_allocations", "lifetime_releases", "physical_samples"))):
        raise ValueError("CUDA lifetime rows disagree with accountable events")
    if (case["peaks"]["cuda_live"][arm] != trace["cupy_live_peak_bytes"]
            or case["peaks"]["cuda_reserved"][arm] != trace["pool_reserved_driver_peak_bytes"]
            or (snapshots[0], snapshots[-1]) != (accounting["cold_trace_baseline_bytes"],
                                                 accounting["completed_device_used_bytes"])
            or measurements.get("dispatch", measurements["baseline"])["device_used_bytes"] != accounting["execution_baseline_bytes"]):
        raise ValueError("CUDA peak and snapshot data differ from the raw trace")
    method = accounting["measurement_method"]
    if method == "pool-allocation-snapshots":
        observed = {(r["device"], r["address"], r["bytes"]) for r in trace["device_usage_after_pool_allocations"]}
        if (trace["async_event_count"] or trace["async_pool_reserved_high_bytes"]
                or not all(tuple(r[1:]) in observed for r in events)):
            raise ValueError("CUDA pool allocation sampling does not cover every lifetime")
        recomputed = max(snapshots)
    elif method == "retained-device-growth":
        if (trace["async_event_count"] or trace["async_pool_reserved_high_bytes"]
                or trace["device_bytes_at_end"] != trace["known_device_peak_bytes"]
                or any(a > b for a, b in zip(snapshots, snapshots[1:]))):
            raise ValueError("CUDA retained memory did not monotonically grow")
        recomputed = snapshots[-1]
    else:
        if (trace["async_event_count"] or trace["async_pool_reserved_high_bytes"]
                or any(trace["snapshot_residual_bytes"].values())):
            raise ValueError("CUDA lifetime trace does not reconcile at markers")
        start = snapshots[0]-trace["markers"]["baseline"]["known_device_bytes"]
        recomputed = start+trace["known_device_peak_bytes"]
    if recomputed != accounting["device_peak_bytes"] or recomputed < max(snapshots):
        raise ValueError("raw CUDA trace does not reproduce the accounted peak")


def _device_lifetimes(csv_text, process, trace):
    entries = []
    for row in csv.reader(csv_text.splitlines()):
        if row[0] == "ns":
            continue
        if row[0] == "# marker":
            entries.append((int(row[1]), row[2], None))
            continue
        if row[0] == "# driver_pool" or row == ["# dropped", "0", "0"]:
            continue
        stamp, op, kind, address, size, pid, device, context, _, asynchronous = map(int, row[:10])
        if kind in (3, 4, 5, 6, 7):
            if stamp <= 0 or op not in (1, 2) or pid != process or device != 0 or asynchronous != 0:
                raise ValueError("CUDA event is outside the measured synchronous device process")
            entries.append((stamp, None, (op, device, context, address, size)))
    active = {}
    baseline_events, markers = [], {}
    known = high = 0
    for _, marker, event in sorted(entries, key=lambda item: item[0]):
        if marker is not None:
            if marker in markers:
                raise ValueError("duplicate CUDA trace marker")
            markers[marker] = known
            continue
        op, device, context, address, size = event
        key = context, address
        if op == 1:
            if key in active or address <= 0 or size <= 0:
                raise ValueError("invalid CUDA allocation lifetime")
            active[key] = size
            known += size
        else:
            known -= active.pop(key)
        high = max(high, known)
        if "baseline" in markers:
            baseline_events.append([op, device, address, size])
    if (markers != {name: data["known_device_bytes"] for name, data in trace["markers"].items()}
            or list(markers) not in (["baseline", "completed"], ["baseline", "dispatch", "completed"])
            or baseline_events != trace["device_lifetimes_after_baseline"]
            or (known, high) != (trace["device_bytes_at_end"], trace["known_device_peak_bytes"])):
        raise ValueError("raw CUDA lifetimes differ from recorded markers and high water")
