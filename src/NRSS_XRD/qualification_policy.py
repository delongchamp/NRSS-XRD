"""Numerical adjudication of independently checked exact and sampled races."""

import random
from math import isfinite
from statistics import median

from .cuda_memory import validate_cuda_budget, validate_cuda_envelope
from .qualification import stable_digest
from .qualification_runner import FAMILIES, SESSION_SEEDS, validate_sessions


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


def _score(plan, record, rules):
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
    validate_sessions(record["sessions"], [dict(id=k, role=v) for k, v in roles.items()], backend)
    session_ids = [session["id"] for session in record["sessions"]]
    if len(set(session_ids)) != len(session_ids) or not all(isinstance(x, str) and x.strip() for x in session_ids):
        raise ValueError("two distinct session process identities are required")
    limits = dict(rules["ceilings"][plan["contract"]])
    if plan["harmonic"]:
        limits.update(rules["harmonic_identity"])
    caps = plan["memory_cap"]
    categories = {"host_rss"} if backend == "numpy" else {"host_rss", "cuda_live", "cuda_reserved", "cuda_total"}
    if set(caps) != categories:
        raise ValueError("memory cap categories changed")
    budget = plan.get("cuda_memory_budget")
    if budget is not None:
        limit = validate_cuda_budget(budget)
        if backend != "cupy" or caps["host_rss"] != 2*2**30 or any(caps[k] != limit for k in categories-{"host_rss"}):
            raise ValueError("device caps differ from the frozen CUDA budget")
        provisional = plan["cuda_provisional_envelope"]
        validate_cuda_envelope(provisional)
        if (provisional["budget"] != budget or provisional["tuning"] != plan["cuda_tuning"]
                or provisional["peak_bytes"] != limit or provisional["required_free_bytes"] != limit):
            raise ValueError("provisional tuning differs from the frozen CUDA memory contract")
    summary = []
    for session in record["sessions"]:
        for name, case in session["cases"].items():
            if any(case[k] != [] for k in ("skips", "failures", "fallbacks")):
                raise ValueError(f"{name} did not execute both routes")
            if set(case["peaks"]) != categories:
                raise ValueError(f"{name} memory evidence changed")
            for category, (base, candidate) in case["peaks"].items():
                relative = budget is None or category == "host_rss"
                if (max(base, candidate) > _positive(caps[category])
                        or (relative and candidate > rules["peak_byte_ratio_max"]*base)):
                    raise ValueError(f"{name} exceeded {category} ceiling")
            if budget is not None:
                for total, entry in zip(case["peaks"]["cuda_total"], case["cuda_accounting"], strict=True):
                    _cuda_accounting(total, entry, budget)
            errors = case["errors"]
            if errors.keys() != limits.keys():
                raise ValueError(f"{name} lacks a mandatory error channel")
            if any(type(e) not in (int, float) or not isfinite(e) or e < 0 or e > limits[k] for k, e in errors.items()):
                raise ValueError(f"{name} exceeded the scientific error limits")
            for pair in case["pairs"]:
                if pair["observed"] != [plan["baseline"], plan["candidate"]] or len(pair["wall_ms"]) != 2:
                    raise ValueError(f"{name} did not time the planned recipes")
                if backend == "cupy":
                    if pair["synchronized"] is not True or len(pair["event_ms"]) != 2:
                        raise ValueError(f"{name} lacks synchronized CUDA events")
                    for measure in pair["event_ms"]:
                        _positive(measure)
            ratio, lower = paired_statistics([item["wall_ms"] for item in case["pairs"]])
            role = roles[name]
            if lower < rules["all_lower_min"]:
                raise ValueError(f"{name} lower bound falls below the retention floor")
            if role == "primary" and (ratio < rules["primary_median_min"] or lower <= rules["primary_lower_strict"]):
                raise ValueError(f"{name} primary speed margin is insufficient")
            if role == "held_out" and ratio < rules["held_out_median_min"]:
                raise ValueError(f"{name} held-out speed regressed")
            summary.append({"session": session["id"], "case": name, "median": ratio, "lower": lower})
    return summary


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
