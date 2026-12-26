"""Numerical adjudication of independently checked exact and sampled races."""

import random
from math import isfinite
from statistics import median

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
    summary = []
    for session in record["sessions"]:
        for name, case in session["cases"].items():
            if any(case[k] != [] for k in ("skips", "failures", "fallbacks")):
                raise ValueError(f"{name} did not execute both routes")
            if set(case["peaks"]) != categories:
                raise ValueError(f"{name} memory evidence changed")
            for category, (base, candidate) in case["peaks"].items():
                if max(base, candidate) > _positive(caps[category]) or candidate > rules["peak_byte_ratio_max"]*base:
                    raise ValueError(f"{name} exceeded {category} ceiling")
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
