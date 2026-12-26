"""Independently evaluate a budget-aware proof using the frozen numeric gates."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import median
from uuid import UUID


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
    require(policy["format"]=="cuda-initial-free-v1", "memory policy version")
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


def score(plan, record, rules):
    require(plan["backend"]=="cupy" and record["executed_backend"]=="cupy" and plan["precision"]==rules["precision"],
            "actual CUDA and precision")
    require(plan["policy"]==fingerprint(rules) and record["plan"]==fingerprint(plan),"immutable policy and plan")
    for key in ("scope","runtime","build","workload","boundary","baseline","candidate"):
        require(isinstance(plan[key],str) and plan[key] and plan[key]==record[key],"identity "+key)
    contract=plan["contract"]
    require(contract in ("exact","sampled") and plan["explicit_sampling"] is (contract=="sampled"),"sampling consent")
    require(type(plan["harmonic"]) is bool and plan["candidate"]!=plan["baseline"],"distinct comparison")
    roles=plan["cases"]
    require(plan["family"] in ("I","W") and len(roles)==3 and set(roles.values())=={"primary","held_out","sentinel"},
            "workflow coverage")
    caps=plan["memory_cap"]
    policy=plan["cuda_memory_budget"]
    check_budget(policy,caps)
    cap=policy["budget_bytes"]
    staging=plan["cuda_provisional_envelope"]
    tuning=plan["cuda_tuning"]
    require(staging==dict(budget=policy,peak_bytes=cap,required_free_bytes=cap,tuning=tuning),
            "frozen provisional envelope")
    require(set(tuning)=={"ray_block","trial_workspace_bytes"}
            and all(type(value) is int and value>=1 for value in tuning.values())
            and tuning["trial_workspace_bytes"]<=cap,"bounded batch tuning")
    require(plan["order_seeds"]==[672413,913987] and len(record["sessions"])==rules["min_sessions"],"two fresh seeded sessions")
    ceilings=dict(rules["ceilings"][contract])
    if plan["harmonic"]:
        ceilings.update(rules["harmonic_identity"])
    seen=set()
    results=[]
    for seed, session in zip(plan["order_seeds"],record["sessions"],strict=True):
        name=session["id"]
        require(type(name) is str and name and name not in seen and session["seed"]==seed,"unique fresh session")
        seen.add(name)
        require(list(session["cases"])==list(roles),"frozen role order")
        for label, role in roles.items():
            case=session["cases"][label]
            require(not any(case[name]!=[] for name in ("skips","failures","fallbacks")),"both public recipes")
            require(len(case["warmups"])==2 and all(type(n) is int and n>=rules["warmups_each"] for n in case["warmups"]),
                    "warmups")
            require(set(case["peaks"])==set(caps),"required resource evidence")
            peaks=case["peaks"]
            for field, values in peaks.items():
                require(len(values)==2 and all(type(value) is int and 0<value<=caps[field] for value in values),
                        "absolute peak "+field)
                if field=="host_rss":
                    require(values[1]<=rules["peak_byte_ratio_max"]*values[0],"host relative peak")
            for live,reserved,total,account in zip(peaks["cuda_live"],peaks["cuda_reserved"],peaks["cuda_total"],
                                                    case["cuda_accounting"],strict=True):
                require(live<=reserved<=total,"device high-water hierarchy")
                charge(account["preexisting_subtracted_bytes"],account,policy,total)
            require(set(case["errors"])==set(ceilings),"all scientific channels")
            for key, value in case["errors"].items():
                require(number(value)<=ceilings[key],"scientific discrepancy "+key)
            order=["AB"]*8+["BA"]*8
            random.Random(f"{seed}|{label}").shuffle(order)
            pairs=case["pairs"]
            require(len(pairs)==rules["pairs"] and [p["order"] for p in pairs]==order,"balanced seeded pairs")
            ratios=[]
            for index, pair in enumerate(pairs):
                require(pair["id"]==f"{seed}/{label}/{index}" and pair["observed"]==[plan["baseline"],plan["candidate"]],
                        "unique pair and executed method")
                require(pair["synchronized"] is True and len(pair["event_ms"])==2,"CUDA timing synchronization")
                for elapsed in pair["event_ms"]:
                    number(elapsed,strict=True)
                incumbent, candidate=pair["wall_ms"]
                ratios.append(number(incumbent,strict=True)/number(candidate,strict=True))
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
    return results


def evaluate(plan, record, rules):
    try:
        return dict(decision="numeric_pass",stats=score(plan,record,rules))
    except (ValueError,KeyError,TypeError,ArithmeticError,IndexError,AttributeError) as error:
        return dict(decision="retain",reason=str(error))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("proof",type=Path)
    p.add_argument("rules",type=Path)
    args=p.parse_args()
    data=json.loads(args.proof.read_text())
    decision=evaluate(data["plan"],data["record"],json.loads(args.rules.read_text()))
    print(json.dumps(decision,indent=2,allow_nan=False))
    if decision["decision"]!="numeric_pass":
        raise SystemExit(2)
