"""Independently evaluate a budget-aware proof using the frozen numeric gates."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
from statistics import median
from uuid import UUID


SP2_FAMILIES = ("ANGLE", "SPARSE", "JOINT", "CBOX", "CGAU", "CEXP", "CDWB", "CEDIT", "CMIX")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def number(value, minimum=0, strict=False):
    require(type(value) in (int,float) and math.isfinite(value), "finite measurement")
    require(value > minimum if strict else value >= minimum, "measurement bounds")
    return value


def check_budget(policy, caps):
    free, remaining, reserved, capacity, cap = [policy[key] for key in (
        "initially_free_bytes","initially_allocated_bytes","driver_reserved_bytes","device_total_bytes","budget_bytes")]
    require(policy["format"] in ("cuda-initial-free-v1", "cuda-initial-free-v2"), "memory policy version")
    if policy["format"] == "cuda-initial-free-v2":
        require(re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", policy["pci_bus_id"]),
                "physical PCI address")
    device = policy["device_uuid"]
    require(device=="GPU-"+str(UUID(device.removeprefix("GPU-"))),"device UUID")
    require(all(type(value) is int and value>=0 for value in (free,remaining,reserved,capacity,cap)), "initial counters")
    require(remaining+reserved+free==capacity and 0<cap<=free, "initial device capacity")
    default = policy["default_budget"]
    require(type(default) is bool and (not default or cap==4*free//5),"80 percent default")
    require(caps==dict(host_rss=2*2**30,cuda_live=cap,cuda_reserved=cap,cuda_total=cap),"frozen byte limits")


def charge(outside, checked, device, size):
    prior, current = (checked[f"{when}_compute_residency_mib"] for when in ("initial", "final"))
    require(all(type(v) is int and v >= 0 for frame in (prior,current) for v in frame.values())
            and set(prior.items()) <= set(current.items()) and len(current)==len(prior)+1,"stable process residency")
    t0,t1 = checked["initial"],checked["final"]
    for snapshot in (t0,t1):
        require(snapshot["total"]==device["device_total_bytes"] and snapshot["reserved"]==device["driver_reserved_bytes"],
                "same physical device capacity")
        require(all(type(snapshot[key]) is int and snapshot[key]>=0 for key in ("used","free")),"known device counters")
        require(snapshot["reserved"]+snapshot["free"]+snapshot["used"]==snapshot["total"],"counter frame accounting")
    before, after = checked["execution_baseline_bytes"],checked["completed_device_used_bytes"]
    peak = checked["device_peak_bytes"]
    source = checked["measurement_method"]
    counts = [checked[k] for k in ("lifetime_allocations","lifetime_releases","physical_samples")]
    require(all(type(n) is int and n >= 0 for n in counts) and counts[-1]>=2,"total lifetime and sample counters")
    require(source in {"pool-allocation-snapshots","reconciled-lifetimes","retained-device-growth"},"device peak method")
    if source in {"pool-allocation-snapshots","retained-device-growth"}:
        require(counts[0]>0 and counts[1]==0,"persistent device allocations")
    if source=="retained-device-growth":
        require(peak==after,"complete retained peak")
    require(checked["device_uuid"]==device["device_uuid"] and outside==t0["used"],"pre-existing occupancy identity")
    require(peak >= max(before,after) and peak <= t0["total"]-t0["reserved"], "absolute device peak")
    require(outside <= min(before,after,t1["used"]) and abs(t1["used"]-after)<=2**20,"device measurement reconciliation")
    require(size+outside==peak and checked["measured_peak_increment_bytes"]+before==peak,"device usage charged exactly once")


def independently_replay_trace(case, arm, raw, account):
    reference = case["cuda_peak_source"][arm]
    require(reference["mode"] == "shared_dedicated_attempt" and all(
        re.fullmatch("[a-f0-9]{64}", reference[k]) for k in ("receipt", "device_sha256", "peaks_sha256")),
        "dedicated trace provenance")
    evidence = raw[reference["receipt"]]
    observed = evidence["trace"]
    require(evidence["evidence"] == reference and type(evidence["process"]) is int and evidence["process"] > 0
            and account["nvml_process_id"] not in account["initial_compute_residency_mib"]
            and account["nvml_process_id"] in account["final_compute_residency_mib"],
            "trace process")
    require(not observed["invalid_or_dropped"] and not observed["pool_hook_errors"], "complete CUDA event coverage")
    raw_device_log = evidence["device_csv"]
    require(hashlib.sha256(raw_device_log.encode()).hexdigest() == reference["device_sha256"]
            and hashlib.sha256((json.dumps(observed, indent=2, sort_keys=True)+"\n").encode()).hexdigest()
            == reference["peaks_sha256"], "exact dedicated trace bytes")
    device_bound_from_log(raw_device_log, evidence["process"], observed)
    start = observed["measurements"]["baseline"]["device_used_bytes"]
    stop = observed["measurements"]["completed"]["device_used_bytes"]
    samples = observed["device_usage_after_pool_allocations"]
    counters = [start]+[item["device_used_bytes"] for item in samples]+[stop]
    events = observed["device_lifetimes_after_baseline"]
    require(account["lifetime_allocations"] == sum(row[0] == 1 for row in events)
            and account["lifetime_releases"] == sum(row[0] == 2 for row in events)
            and account["physical_samples"] == len(counters), "actual event counts")
    for category, field in (("cuda_live", "cupy_live_peak_bytes"), ("cuda_reserved", "pool_reserved_driver_peak_bytes")):
        require(case["peaks"][category][arm] == observed[field], "allocator " + category)
    dispatch = observed["measurements"].get("dispatch", observed["measurements"]["baseline"])["device_used_bytes"]
    require(start == account["cold_trace_baseline_bytes"] and stop == account["completed_device_used_bytes"]
            and dispatch == account["execution_baseline_bytes"],
            "baseline and completion matched")
    method = account["measurement_method"]
    require(observed["async_event_count"] == 0 and observed["async_pool_reserved_high_bytes"] == 0,
            "no unreconciled async allocation")
    if method == "reconciled-lifetimes":
        require(set(observed["snapshot_residual_bytes"].values()) == {0}, "reconciled physical markers")
        bound = observed["known_device_peak_bytes"]+start-observed["markers"]["baseline"]["known_device_bytes"]
    elif method == "retained-device-growth":
        require(counters == sorted(counters) and observed["device_bytes_at_end"] == observed["known_device_peak_bytes"],
                "complete retained lifetime trace")
        bound = stop
    else:
        sampled = {(item["device"], item["address"], item["bytes"]) for item in samples}
        require(all(tuple(row[1:]) in sampled for row in events), "all pool events were independently sampled")
        bound = max(counters)
    require(bound >= max(counters) and bound == account["device_peak_bytes"], "raw trace reproduces device peak")


def device_bound_from_log(contents, process, declared):
    timeline = []
    for line in contents.splitlines():
        columns = line.split(",")
        entry = columns[0]
        if entry == "# marker":
            timeline.append((int(columns[1]), columns[2]))
        elif entry in ("# driver_pool", "ns") or columns == ["# dropped", "0", "0"]:
            continue
        else:
            values = list(map(int, columns[:10]))
            if values[2] in (3, 4, 5, 6, 7):
                timeline.append((values[0], values[1:]))
    blocks = {}
    markers = []
    events = []
    in_use = maximum = 0
    for timestamp, item in sorted(timeline, key=lambda row: row[0]):
        require(timestamp > 0, "valid CUDA event timestamp")
        if isinstance(item, str):
            markers.append(item)
            require(declared["markers"][item]["known_device_bytes"] == in_use, "replayed marker")
        else:
            command, _, address, size, owner, device, context, _, asynchronous = item
            require(owner == process and device == 0 and asynchronous == 0 and command in (1, 2),
                    "synchronous trace of measured process")
            location = (context, address)
            if command == 2:
                in_use -= blocks.pop(location)
            else:
                require(address > 0 and size > 0 and location not in blocks, "nonoverlapping CUDA lifetime")
                blocks[location] = size
                in_use += size
                maximum = max(maximum, in_use)
            if "baseline" in markers:
                events.append([command, device, address, size])
    require(markers in (["baseline", "completed"], ["baseline", "dispatch", "completed"])
            and set(markers) == set(declared["markers"]), "CUDA marker ordering")
    require(events == declared["device_lifetimes_after_baseline"]
            and maximum == declared["known_device_peak_bytes"] and in_use == declared["device_bytes_at_end"],
            "recomputed CUDA lifetimes and high water")


def score(plan, record, rules, *, only=None):
    def checking(gate):
        return only is None or only == gate

    backend = plan["backend"]
    cuda = backend == "cupy"
    contract = plan["contract"]
    if checking("identity"):
        require(backend in ("numpy", "cupy") and record["executed_backend"] == backend
                and plan["precision"] == rules["precision"], "actual backend and precision")
        require(plan["policy"]==fingerprint(rules) and record["plan"]==fingerprint(plan),"immutable policy and plan")
        for key in ("scope","runtime","build","workload","boundary","baseline","candidate"):
            require(isinstance(plan[key],str) and plan[key] and plan[key]==record[key],"identity "+key)
        if "physical_inputs_sha256" in plan:
            require(re.fullmatch("[a-f0-9]{64}", plan["physical_inputs_sha256"])
                    and record["physical_inputs_sha256"] == plan["physical_inputs_sha256"], "physical input fingerprint")
        require(contract in ("exact","sampled") and plan["explicit_sampling"] is (contract=="sampled"),"sampling consent")
        require(type(plan["harmonic"]) is bool and plan["candidate"]!=plan["baseline"],"distinct comparison")
    caps=plan["memory_cap"]
    policy = plan.get("cuda_memory_budget")
    if checking("memory"):
        if cuda:
            check_budget(policy, caps)
        else:
            require(policy is None and caps == {"host_rss": 2*2**30}, "CPU host limits")
    v2 = cuda and policy is not None and policy["format"] == "cuda-initial-free-v2"
    family = plan["family"]
    roles = plan["cases"]
    ordered = plan.get("ordered_cases", list(roles))
    if checking("identity"):
        legacy = ("B", "M", "R", "E", "S", "H", "P172", "P075", "T", "I", "W", "O1", "O2", "O3", "ET")
        families = (*legacy, *SP2_FAMILIES) if v2 or not cuda else ("I", "W")
        require(family in families and len(roles) == 3 and set(roles.values()) == {"primary", "held_out", "sentinel"},
                "workflow coverage")
        require(len(ordered) == len(roles) and set(ordered) == set(roles), "distinct ordered roles")
        if family in SP2_FAMILIES:
            descriptor = plan["physical_descriptor"]
            require(fingerprint(descriptor) == plan["physical_inputs_sha256"] and descriptor["family"] == family,
                    "canonical SP2 physical descriptor")
            ordered_roles = descriptor["ordered_roles"]
            reference = descriptor["roles"]
            require(ordered_roles == ordered and reference.keys() == roles.keys(), "SP2 physical role sequence")
            digests = {role: fingerprint(reference[role]) for role in ordered}
            require(len(set(digests.values())) == len(ordered) and digests == plan["role_digests"],
                    "distinct canonical SP2 roles")
            for session in record["sessions"]:
                require(session["cases"].keys() == roles.keys()
                        and all(session["cases"][role]["role_sha256"] == digests[role] for role in ordered),
                        "recorded SP2 physical role identities")
            if family.startswith("C"):
                for key in ("cw_descriptor_sha256", "cw_inputs_sha256"):
                    require(re.fullmatch("[a-f0-9]{64}", record[key]) and record[key] == plan[key],
                            "window source fingerprint "+key)
                require(plan["cw_case_sha256"] == record["cw_case_sha256"] == digests,
                        "window case fingerprints")
    namespace = f"{backend}/{family}/{plan['scope']}/{plan['point_id']}/" if "point_id" in plan else ""
    if checking("memory") and cuda:
        cap = policy["budget_bytes"]
        tuning = plan["cuda_tuning"]
        expected = dict(budget=policy, peak_bytes=cap, required_free_bytes=cap, tuning=tuning)
        if v2:
            expected["family"] = family
            bounds = dict(ray_block=min(2**31-1, cap//24), trial_workspace_bytes=cap) if family in ("I", "W") else {}
            if family in SP2_FAMILIES:
                bounds["trial_workspace_bytes"] = cap
                if family in ("ANGLE","SPARSE","JOINT"):
                    bounds["pole_block"] = min(2**31-1, cap//16)
                require(isinstance(tuning, dict) and tuning.keys() == bounds.keys(),
                        "complete tuned CUDA contract")
            require(isinstance(tuning, dict) and tuning.keys() <= bounds.keys()
                    and all(type(value) is int and 1 <= value <= bounds[key] for key, value in tuning.items()),
                    "bounded family tuning")
        else:
            require(set(tuning) == {"ray_block", "trial_workspace_bytes"}
                    and all(type(value) is int and value >= 1 for value in tuning.values())
                    and tuning["trial_workspace_bytes"] <= cap, "bounded batch tuning")
        require(plan["cuda_provisional_envelope"] == expected, "frozen provisional envelope")
    if checking("identity"):
        require(plan["order_seeds"] == [672413,913987], "frozen seeds")
    if checking("execution"):
        require(len(record["sessions"]) == rules["min_sessions"], "two fresh seeded sessions")
    ceilings=dict(rules["ceilings"][contract])
    if plan["harmonic"]:
        ceilings.update(rules["harmonic_identity"])
    seen=set()
    results=[]
    cold, incremental = 0, 1
    for seed, session in zip(plan["order_seeds"],record["sessions"],strict=True):
        name=session["id"]
        if checking("execution"):
            require(type(name) is str and name and name not in seen and session["seed"]==seed,"unique fresh session")
            seen.add(name)
            require(list(session["cases"]) == ordered, "frozen role order")
        for label in ordered:
            role = roles[label]
            case=session["cases"][label]
            if checking("execution"):
                require(not any(case[name]!=[] for name in ("skips","failures","fallbacks")),"both public recipes")
                require(len(case["warmups"])==2 and all(type(n) is int and n>=rules["warmups_each"] for n in case["warmups"]),
                        "warmups")
            if checking("memory"):
                require(set(case["peaks"])==set(caps),"required resource evidence")
                peaks=case["peaks"]
                for field, values in peaks.items():
                    require(len(values)==2 and all(type(value) is int and 0<value<=caps[field] for value in values),
                            "absolute peak "+field)
                    if field=="host_rss":
                        require(values[1]<=rules["peak_byte_ratio_max"]*values[0],"host relative peak")
                if cuda:
                    for arm, (live,reserved,total,account) in enumerate(zip(peaks["cuda_live"],peaks["cuda_reserved"],
                            peaks["cuda_total"],case["cuda_accounting"],strict=True)):
                        require(live<=reserved<=total,"device high-water hierarchy")
                        charge(account["preexisting_subtracted_bytes"],account,policy,total)
                        if v2:
                            independently_replay_trace(case, arm, record["cuda_peak_traces"], account)
                    if role == "primary":
                        cold = max(cold, peaks["cuda_total"][1])
                        incremental = max(incremental, case["cuda_accounting"][1]["measured_peak_increment_bytes"])
            if checking("science"):
                require(set(case["errors"])==set(ceilings),"all scientific channels")
                for key, value in case["errors"].items():
                    require(number(value)<=ceilings[key],"scientific discrepancy "+key)
            pairs = case["pairs"]
            if checking("execution"):
                order=["AB"]*8+["BA"]*8
                random.Random(f"{seed}|{label}").shuffle(order)
                require(len(pairs)==rules["pairs"] and [p["order"] for p in pairs]==order,"balanced seeded pairs")
                for index, pair in enumerate(pairs):
                    require(pair["id"]==f"{namespace}{seed}/{label}/{index}" and pair["observed"]==[plan["baseline"],plan["candidate"]],
                            "unique pair and executed method")
                    if cuda:
                        require(pair["synchronized"] is True and len(pair["event_ms"])==2,"CUDA timing synchronization")
                        for elapsed in pair["event_ms"]:
                            number(elapsed,strict=True)
            if not checking("timing"):
                continue
            require(len(pairs) == rules["pairs"], "required number of timing pairs")
            ratios = [number(a, strict=True)/number(b, strict=True) for a, b in (p["wall_ms"] for p in pairs)]
            bs=rules["bootstrap"]
            rng=random.Random(bs["seed"])
            lower=sorted(median(rng.choices(ratios,k=len(ratios))) for _ in range(bs["draws"]))[bs["sorted_index_zero_based"]]
            middle=median(ratios)
            require(lower>=rules["all_lower_min"],"retention lower bound "+label)
            if role=="primary":
                require(middle>=rules["primary_median_min"] and lower>rules["primary_lower_strict"],"primary speed "+label)
            elif role=="held_out":
                require(middle>=rules["held_out_median_min"],"held-out speed "+label)
            results.append(dict(session=name,case=label,median=middle,lower=lower))
    if checking("memory") and v2:
        require(record["cuda_memory_envelope"] == expected | dict(peak_bytes=cold, required_free_bytes=incremental),
                "envelope from all primary peaks")
    return results


def evaluate(plan, record, rules):
    try:
        return dict(decision="numeric_pass",stats=score(plan,record,rules))
    except (ValueError,KeyError,TypeError,ArithmeticError,IndexError,AttributeError) as error:
        return dict(decision="retain",reason=str(error))


def adjudicate(plan, record, rules):
    checks, reasons, statistics = {}, {}, []
    for key in ("identity", "execution", "science", "memory", "timing"):
        try:
            result = score(plan, record, rules, only=key)
        except (ValueError, KeyError, TypeError, ArithmeticError, IndexError, AttributeError) as error:
            checks[key] = False
            reasons[key] = str(error)
        else:
            checks[key] = True
            if key == "timing":
                statistics = result
    return dict(decision="numeric_pass" if all(checks.values()) else "retain",
                gates=checks, reasons=reasons, stats=statistics)


def verify_signals(plan, record, rules, ledger):
    """Check stored paired arrays against their frozen references and limits."""
    import numpy as np

    files = {(row["seed"], row["case"]): row for row in ledger}
    count = sum(len(session["cases"]) for session in record["sessions"])
    require(len(files) == len(ledger) == count, "complete output array ledger")
    limits = rules["ceilings"][plan["contract"]]
    preserve = 2 if plan["family"].startswith("O") else 0

    def visible(value, expected):
        require(value.shape == expected.shape and value.dtype == expected.dtype, "exact shape and dtype")
        support = np.isfinite(expected)
        require(np.array_equal(np.isfinite(value), support)
                and np.array_equal(value[~support], expected[~support], equal_nan=True),
                "exact nonfinite support")
        return np.where(support, value, 0), np.where(support, expected, 0), support

    def bound(error, scale, test, mask=True):
        divided = np.divide(error, scale, out=error.copy(), where=np.asarray(scale) != 0.)
        require(not np.any(mask & (scale == 0.) & (error != 0.)), "exact dark channel "+test)
        maximum = float(np.max(np.where(mask, divided, 0.)))
        require(maximum <= limits[test], f"paired output {test} at {maximum:.8g}")
        return maximum

    reports = []
    for session in record["sessions"]:
        for name, case in session["cases"].items():
            row = files[session["seed"], name]
            path = Path(row["path"])
            with path.open("rb") as stream:
                require(hashlib.file_digest(stream, "sha256").hexdigest() == row["sha256"] == case["output_array_sha256"],
                        "output archive hash")
            maxima = {}
            with np.load(path, allow_pickle=False) as store:
                expected = store["expected"]
                power_axes = (plan.get("physical_descriptor") or {}).get("roles", {}).get(name, {}).get("power_axes")
                if plan["family"] in SP2_FAMILIES:
                    require(power_axes is not None and len(power_axes) == expected.ndim
                            and power_axes.count("ray") == 1, "ordered SP2 array axes")
                    require(("expected_J" in store) == (plan["family"] not in ("CGAU", "CEXP")),
                            "required Jones evidence")
                    require(("expected_paths" in store) == (plan["family"] in ("ANGLE", "SPARSE", "JOINT", "CMIX")),
                            "required signed paths")
                axis = ((power_axes.index("ray"),) if power_axes is not None
                        else tuple(range(preserve, expected.ndim-2)))
                for i, pair in enumerate(case["pairs"]):
                    for arm in range(2):
                        x, y, support = visible(store[f"pair_{i:02d}_arm_{arm}"], expected)
                        scores = {}
                        if np.iscomplexobj(expected):
                            scores["amplitude_scaled"] = bound(abs(x-y), abs(y).max(axis=axis, keepdims=True),
                                                               "amplitude_scaled")
                            x, y = abs(x)**2, abs(y)**2
                        if "expected_J" in store:
                            v, w, _ = visible(store[f"pair_{i:02d}_jones_{arm}"], store["expected_J"])
                            jones_axis = (-3,-2,-1) if power_axes is not None else axis
                            scores["amplitude_scaled"] = bound(abs(v-w), abs(w).max(axis=jones_axis, keepdims=True),
                                                               "amplitude_scaled")
                        if "expected_paths" in store:
                            v, w, _ = visible(store[f"pair_{i:02d}_paths_{arm}"], store["expected_paths"])
                            paths_score = bound(abs(v-w), abs(w).max(axis=(-5,-4,-3), keepdims=True),
                                                "amplitude_scaled")
                            scores["amplitude_scaled"] = max(scores["amplitude_scaled"], paths_score)
                        signed = x-y
                        error = abs(signed)
                        peak = abs(y).max(axis=axis, keepdims=True)
                        weak = support & (abs(y) <= rules["weak_below_power_fraction"]*peak)
                        scores["power_peak"] = bound(error, peak, "power_peak")
                        scores["weak_scaled"] = bound(error, peak, "weak_scaled", weak)
                        scores["weak_absolute_e2"] = bound(error, np.asarray(1.), "weak_absolute_e2", weak)
                        scores["resolved_relative"] = bound(error, abs(y), "resolved_relative", support & ~weak)
                        scores["integrated_relative"] = bound(abs(signed.sum(axis=axis)), abs(y.sum(axis=axis)),
                                                             "integrated_relative")
                        if plan["harmonic"]:
                            imaginary = number(pair["imaginary_peak"][arm])
                            require(imaginary <= rules["harmonic_identity"]["imaginary_peak"]
                                    and scores["power_peak"] <= rules["harmonic_identity"]["same_interpolant_power_peak"],
                                    "raw harmonic identity")
                            scores["imaginary_peak"] = imaginary
                        for key, val in scores.items():
                            if val >= maxima.get(key, {}).get("value", -1.):
                                at = np.unravel_index(error.argmax(), error.shape)
                                maxima[key] = dict(value=val, pair=i, arm=arm, max_absolute_power_index=list(map(int, at)),
                                                   signed_power_error=float(signed[at]))
            reports.append(dict(seed=session["seed"], case=name, sha256=row["sha256"], maxima=maxima))
    return reports


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("proof",type=Path)
    p.add_argument("rules",type=Path)
    p.add_argument("--all-gates", action="store_true")
    p.add_argument("--arrays", type=Path)
    p.add_argument("--sp2", type=Path)
    p.add_argument("--release-science", type=Path)
    args=p.parse_args()
    data=json.loads(args.proof.read_text())
    scorer = adjudicate if args.all_gates else evaluate
    rules = json.loads(args.rules.read_text())
    decision = scorer(data["plan"], data["record"], rules)
    plan = data["plan"]
    if "release_science_sha256" in plan or args.sp2 is not None or args.release_science is not None:
        from sp2_science import sha, verify_science

        require(args.sp2 is not None and args.release_science is not None and args.all_gates,
                "SP2 proof needs the frozen installed scientific inputs")
        require(sha(args.release_science) == plan.get("release_science_sha256"), "changed scientific receipt")
        verify_science(args.release_science,args.sp2,plan["revision"],plan["build"])
    if args.arrays:
        if not args.all_gates:
            p.error("--arrays requires --all-gates")
        try:
            decision["paired_signal_audit"] = verify_signals(
                data["plan"], data["record"], rules, json.loads(args.arrays.read_text()),
            )
        except (OSError, ValueError, ArithmeticError, KeyError, TypeError, IndexError) as error:
            decision["decision"] = "retain"
            decision["gates"]["science"] = False
            decision["reasons"]["science"] = str(error)
    print(json.dumps(decision,indent=2,allow_nan=False))
    if decision["decision"]!="numeric_pass":
        raise SystemExit(2)
