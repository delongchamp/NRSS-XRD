"""Freeze and execute build-private continuation qualification using installed code."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
import sys

from NRSS_XRD import get_backend_info
from NRSS_XRD.cuda_memory import validate_cuda_envelope
from NRSS_XRD.qualification import package_code_digest, stable_digest
from NRSS_XRD.qualification_policy import paired_statistics, score_scope
from NRSS_XRD.qualification_runner import FAMILIES, SESSION_SEEDS, FrozenCampaign
from NRSS_XRD.qualified_recipes import publish_qualified_recipe
from qualify_exact_jones import ARMS, CASES, _case
from qualify_finite_workflows import FAMILIES as FINITE_WORKFLOWS, ROLES, cases as finite_cases
from cuda_budget_device import make_budget


SCRIPTS = Path(__file__).resolve().parent


def sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def put(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def get(path):
    return json.loads(path.read_text())


def _environment(backend):
    keys = ("CUDA_VISIBLE_DEVICES", "CUPY_CACHE_DIR", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
            "MKL_NUM_THREADS", "MKL_DYNAMIC", "BLIS_NUM_THREADS", "NPY_DISABLE_CPU_FEATURES")
    env = {name: os.environ[name] for name in keys if name in os.environ}
    if backend == "cupy" and not env.get("CUDA_VISIBLE_DEVICES"):
        raise ValueError("freeze one visible CUDA device")
    return env


def _attempt(root, name):
    stage = root/"stages"/name
    current = get(stage/"current.json")
    return stage/f"attempt-{current['attempt']:04d}"/"result"


def freeze(args):
    job = args.manifest.resolve().parent
    job.mkdir()
    backend, e = args.backend, args.packet.resolve()
    fc, wheel, source = args.fc.resolve(), args.wheel.resolve(), args.source.resolve()
    policy = fc/"inputs/cv/policy/gates.json"
    recorded = _environment(backend)
    budget = None
    workspace = None
    if args.cuda_budget_screen:
        budget = make_budget(recorded["CUDA_VISIBLE_DEVICES"],args.cuda_budget_bytes)
        workspace = get(args.cuda_budget_screen.resolve())
        if workspace["budget"]["device_uuid"] != budget["device_uuid"]:
            raise ValueError("screen and qualification require the same physical CUDA device")
        candidates = [row for row in workspace["rows"] if row["tuning"] == workspace["selected"]
                      and row["arm"] == "compact_batch" and row["screen"]["eligibility_arms_executed"]
                      and row["peak"].get("cuda_total",budget["budget_bytes"]+1) <= budget["budget_bytes"]]
        if {row["guard"] for row in candidates} != {0,1,2}:
            raise ValueError("the selected batch must have a measured peak and a valid screen for every role")
    identity = {"backend": get_backend_info(backend), "environment": recorded,
                "affinity": sorted(os.sched_getaffinity(0)), "python": sys.executable,
                "uname": list(os.uname()), "policy": sha(policy)}
    if backend == "cupy":
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() != 1:
            raise ValueError("freeze one visible CUDA device")
        identity["pci"] = cp.cuda.Device(0).pci_bus_id
        identity["default_stream"] = cp.cuda.get_current_stream().ptr
        identity["initial_free_bytes"] = cp.cuda.runtime.memGetInfo()[0]
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"], text=True).strip():
        raise ValueError("freeze the committed source")
    entries = [wheel, source/"uv.lock", policy, fc/"SHA256SUMS", fc/"policy/recheck.py",
               fc/"inputs/cv/policy/decision.py", e/"SOURCE.sha256"]
    for line in (e/"SOURCE.sha256").read_text().splitlines():
        _, relative = line.split("  ", 1)
        parts = Path(relative).parts
        if parts[0] == "reference" or parts[:3] in (
                ("bulk", "pgBTTT_GIRXRD", "audit"), ("bulk", "pgBTTT_GIRXRD", "tables")):
            entries.append(e/relative)
    entries.extend(sorted(SCRIPTS.glob("*.py")))
    if args.trace_library:
        entries.append(args.trace_library.resolve())
    if args.release_science:
        entries.append(args.release_science.resolve())
    if workspace is not None:
        entries.append(args.cuda_budget_screen.resolve())
    wheel_sha = sha(wheel)
    primary = next(iter(CASES))
    case_scopes = {}
    for name in (() if budget else CASES):
        calc, region = _case(e, name, backend)("direct")
        case_scopes[name] = calc.jones_recipe_scope(region, return_paths=True)
    scope = case_scopes.get(primary)
    caps = {"host_rss": 2*2**30}
    if budget:
        caps.update(dict.fromkeys(("cuda_live","cuda_reserved","cuda_total"),budget["budget_bytes"]))
    elif backend == "cupy":
        caps.update(dict.fromkeys(("cuda_live", "cuda_reserved"), min(8*2**30, int(identity["initial_free_bytes"]*.65))))
        caps["cuda_total"] = 8*2**30
    stages = []
    def stage(family, name, script, command, outputs, *, needs=()):
        stages.append(dict(family=family, id=name, backend=backend, needs=list(needs),
                           argv=[str(SCRIPTS/script), *map(str, command)], outputs=list(outputs), environment=recorded))

    def jones(name, extra, outputs, *, needs=()):
        stage("E", name, "qualify_exact_jones.py", (e, "result", policy, "--backend", backend, *extra),
              ["result/"+name for name in outputs], needs=needs)

    if budget is None:
        jones("E-science", (), ["science.json", *[k+".npz" for k in CASES]])
        for seed in SESSION_SEEDS:
            jones(f"E-session-{seed}", ("--seed", seed), ["session.json", *[k+".npz" for k in CASES]], needs=["E-science"])
        for name in CASES:
            for arm in range(2):
                identifier = f"E-memory-{name}-{arm}"
                options = ["--memory-case", name, "--memory-arm", arm]
                if backend == "cupy":
                    options.extend(["--trace-library", args.trace_library.resolve()])
                jones(identifier, options, ["memory.json"], needs=["E-science"])
    screens = set(FAMILIES if args.screen_all else args.screen_family or [])
    for name in (family for family in FAMILIES if family in screens and family != "E"):
        stage(name, f"{name}-screen", "qualification_cases.py",
              (e, "result", "--backend", backend, "--family", name, "--samples", 3),
              ["result/screen.json", "result/arrays.npz"])
    if budget is None:
        mandatory = [stage["id"] for stage in stages if stage["family"] == "E"]
        stage("E", "score-replay-E", Path(__file__).name, ("score", args.manifest.resolve()),
              ["result/decision.json", "result/proof.json"], needs=mandatory)
    plan = dict(family="E", scope=scope, revision=revision, build=wheel_sha, backend=backend,
                order_seeds=list(SESSION_SEEDS), policy=stable_digest(get(policy)), runtime=stable_digest(identity),
                workload=stable_digest(list(case_scopes.items())), observable="path Jones", precision="complex128",
                contract="exact", harmonic=False, explicit_sampling=False,
                boundary="prepared path Jones to synchronized host", baseline=ARMS[0], candidate=ARMS[1],
                cases={name: row[0] for name, row in CASES.items()}, memory_cap=caps)
    active = job/"qualified"/wheel_sha/backend/"active.json"
    registry = str(active.relative_to(job))
    activations = [] if budget else [dict(registry=registry, scope=scope, family="E")]
    workflows = {}
    for family in args.qualify_family or []:
        tuning = None if workspace is None else workspace["selected"]
        sample = finite_cases(family, backend, e, cuda_tuning=tuning)
        names = list(sample)
        if family == "B" and args.born_primary_reflections:
            # The independent 257-reflection scope can qualify separately from the 401-energy screen.
            names[:2] = reversed(names[:2])
        point_scopes = {name: case.scope for name, case in sample.items()}
        primary_scope = point_scopes[names[0]]
        baseline, candidate = sample[names[0]].names
        workflows[family] = {
            **plan, "family": family, "scope": primary_scope, "point_scopes": point_scopes,
            "workload": stable_digest(list(point_scopes.items())),
            "boundary": "complete finite request through synchronized host",
            "observable": {"B": "signed tensor amplitudes", "M": "ordered signed species power",
                           "R": "signed projected powers and mean Jones",
                           "H": "ordered finite-population edit powers", "I": "physical pixel integrals",
                           "W": "scan detector counts and fixed/moving peak areas"}[family],
            "cases": dict(zip(names, ROLES, strict=True)), "baseline": baseline,
            "candidate": candidate, "harmonic": family == "R",
        }
        if budget:
            provision = dict(budget=budget,peak_bytes=budget["budget_bytes"],
                             required_free_bytes=budget["budget_bytes"],tuning=tuning)
            validate_cuda_envelope(provision)
            workflows[family].update(cuda_memory_budget=budget,cuda_provisional_envelope=provision,
                                     cuda_tuning=tuning)
        activations.append(dict(registry=registry, scope=primary_scope, family=family))
        cli = (args.manifest.resolve(), "result", "--family", family)
        dependencies = []
        for seed in SESSION_SEEDS:
            sid = f"{family}-session-{seed}"
            stage(family, sid, "qualify_finite_workflows.py", (*cli, "--seed", seed),
                  ["result/session.json", *[f"result/{name}.npz" for name in names]])
            dependencies.append(sid)
        for name in names:
            for arm in range(2):
                mid = f"{family}-memory-{name}-{arm}"
                options = ("--trace-library", args.trace_library.resolve()) if args.trace_library else ()
                outputs = ["result/memory.json"]
                if budget:
                    outputs.extend(("result/trace/peaks.json","result/trace/device.csv"))
                stage(family, mid, "qualify_finite_workflows.py",
                      (*cli, "--case", name, "--arm", arm, *options), outputs)
                dependencies.append(mid)
        stage(family, f"score-replay-{family}", Path(__file__).name,
              ("score", args.manifest.resolve(), "--family", family),
              ["result/decision.json", "result/proof.json"], needs=dependencies)
    put(args.manifest, dict(format=1, implementation=package_code_digest(), interpreter=sys.executable,
                            wheel_sha256=wheel_sha, inputs=[dict(path=str(x), sha256=sha(x)) for x in entries],
                            stages=stages, activations=activations, workflows=workflows,
                            exact_jones=None if budget else plan, environment_identity=identity, fc=str(fc), data=str(e),
                            execution="isolated rehearsal" if not args.release_science else "candidate qualification",
                            release_science=None if not args.release_science else str(args.release_science.resolve())))
    manifest = FrozenCampaign(args.manifest)
    print(json.dumps({"manifest": str(args.manifest), "sha256": manifest.identity, "stages": len(stages)}, indent=2))


def score(args):
    manifest = FrozenCampaign(args.manifest)
    family = args.family
    plan = manifest.plan["exact_jones"] if family == "E" else manifest.plan["workflows"][family]
    budget = plan.get("cuda_memory_budget")
    backend = plan["backend"]
    labels = [plan["baseline"], plan["candidate"]]
    fc = Path(manifest.plan["fc"])
    policy = fc/"inputs/cv/policy/gates.json"
    here = Path.cwd()/"result"
    here.mkdir()
    if family == "E":
        previous = _attempt(manifest.root, "E-science")
        science = get(previous/"science.json")
        if any(row["metrics"][-1] for row in science["cases"]):
            raise ValueError("a required science row failed")
    sessions, stats = [], []
    for seed in SESSION_SEEDS:
        row = get(_attempt(manifest.root, f"{family}-session-{seed}")/"session.json")
        for name, case in row["cases"].items():
            arms = [get(_attempt(manifest.root, f"{family}-memory-{name}-{arm}")/"memory.json") for arm in range(2)]
            if [a["arm"] for a in arms] != labels or any(a["case"] != name or a["backend"] != backend for a in arms):
                raise ValueError("dedicated peak measurement identity drift")
            case["fallbacks"].extend([["memory", arm["arm"], seen]
                                      for arm in arms for seen in arm.get("observed", []) if seen != arm["arm"]])
            case["peaks"] = {k: [a["peaks"][k] for a in arms] for k in plan["memory_cap"]}
            if budget:
                case["cuda_accounting"] = [arm.get("cuda_accounting") for arm in arms]
            med, lower = paired_statistics([r["wall_ms"] for r in case["pairs"]])
            stats.append(dict(seed=seed, case=name, median=med, lower=lower))
        sessions.append(row)
    record = {k: plan[k] for k in ("runtime", "build", "workload", "boundary", "baseline", "candidate", "scope")}
    record.update(plan=stable_digest(plan), executed_backend=backend, sessions=sessions)
    proof = dict(plan=plan, record=record)
    target = here/"proof.json"
    put(target, proof)
    production = score_scope(plan, record, get(policy))
    checker = [str(SCRIPTS/"recheck_cuda_budget.py"),str(target),str(policy)] if budget else [
        str(fc/"policy/recheck.py"),str(target),
    ]
    check = subprocess.run([sys.executable, "-B", *checker], capture_output=True, text=True)
    if check.returncode not in (0, 2):
        raise RuntimeError(check.stderr)
    independent = json.loads(check.stdout)
    if (production["decision"] != independent["decision"]
            or production.get("stats") != independent.get("stats")):
        raise RuntimeError("independent policy disagrees with the installed scorer")
    report = dict(production=production, independent=independent, all_pair_statistics=stats,
                  scope=plan["scope"], execution=manifest.plan["execution"])
    if production["decision"] == "numeric_pass" and manifest.plan["release_science"]:
        gate = Path(manifest.plan["release_science"])
        written = get(gate)
        if written["wheel_sha256"] != plan["build"] or written["scientific_acceptance"] != "passed":
            raise ValueError("publish only a scientifically accepted wheel")
        activation, = [item for item in manifest.plan["activations"] if item.get("family", "E") == family]
        registry = manifest.root/activation["registry"]
        root_env = os.environ.copy()
        receipts = []
        primary_case, = [name for name, role in plan["cases"].items() if role == "primary"]
        primary_peak = record["sessions"][0]["cases"][primary_case]["peaks"]

        def replay(path, token=None):
            output = here/f"replay-{len(receipts):02}"
            env = root_env | ({"NRSS_XRD_QUALIFICATION_READBACK": token} if token is not None else {})
            if family == "E":
                command = [sys.executable, str(SCRIPTS/"qualify_exact_jones.py"), manifest.plan["data"], str(output),
                           str(policy), "--backend", backend, "--replay-case", next(iter(CASES)), "--registry", str(path)]
            else:
                command = [sys.executable, str(SCRIPTS/"qualify_finite_workflows.py"), str(manifest.manifest), str(output),
                           "--family", family, "--case", primary_case, "--registry", str(path)]
                if budget:
                    command.extend(("--fallback-pool-limit",str(2*primary_peak["cuda_reserved"][0])))
            subprocess.run(command, env=env, check=True)
            result = get(output/"replay.json")
            limits = dict(get(policy)["ceilings"]["exact"])
            if plan["harmonic"]:
                limits.update(get(policy)["harmonic_identity"])
            if result["scientific_errors"].keys() != limits.keys() or any(
                    value > limits[key] for key, value in result["scientific_errors"].items()):
                raise ValueError("fresh automatic replay exceeded scientific bounds")
            receipts.append(result)
            return result

        active = get(registry)["active"].get(plan["scope"]) if registry.exists() else None
        if active is None:
            certificate = dict(verified_gates="passed",plan_digest=stable_digest(plan),evidence_digest=sha(target))
            if budget:
                peak = record["sessions"][0]["cases"][primary_case]
                envelope = dict(budget=budget,peak_bytes=peak["peaks"]["cuda_total"][1],
                                required_free_bytes=max(1,peak["cuda_accounting"][1]["measured_peak_increment_bytes"]),
                                tuning=plan["cuda_tuning"])
                validate_cuda_envelope(envelope)
                certificate["cuda_memory"] = report["cuda_memory_envelope"] = envelope
            report["publication"] = publish_qualified_recipe(registry, scope=plan["scope"], recipe=plan["candidate"],
                    certificate=certificate,
                    verify=replay, verify_published=replay)
        else:
            proof_path = registry.parent/f"proof-{active['proof']}.json"
            evidence = get(proof_path)
            if (sha(proof_path) != active["proof"] or evidence["plan_digest"] != stable_digest(plan)
                    or evidence["evidence_digest"] != sha(target) or active["recipe"] != plan["candidate"]):
                raise ValueError("existing activation differs from the verified proof")
            if budget:
                report["cuda_memory_envelope"] = evidence["cuda_memory"]
            report["publication"] = {"reopened_existing": replay(registry)}
        report["fresh_active_readback"] = replay(registry)
    put(here/"decision.json", report)
    print(production)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="mode", required=True)
    af = actions.add_parser("freeze")
    af.add_argument("manifest", type=Path)
    af.add_argument("--backend", required=True, choices=("numpy", "cupy"))
    for name in ("packet", "fc", "wheel", "source"):
        af.add_argument("--"+name, type=Path, required=True)
    af.add_argument("--trace-library", type=Path)
    af.add_argument("--release-science", type=Path)
    screen = af.add_mutually_exclusive_group()
    screen.add_argument("--screen-all", action="store_true")
    screen.add_argument("--screen-family", action="append", choices=[family for family in FAMILIES if family != "E"])
    af.add_argument("--qualify-family", action="append", choices=FINITE_WORKFLOWS)
    af.add_argument("--cuda-budget-screen", type=Path, help="Select a measured tuning under the initial-free CUDA policy")
    af.add_argument("--cuda-budget-bytes", type=int, help="Override the default budget of 80 percent of initially free VRAM")
    af.add_argument("--born-primary-reflections", action="store_true",
                    help="place the 257-reflection Born workload first and guard it with the dense energy scan")
    sa = actions.add_parser("score")
    sa.add_argument("manifest", type=Path)
    sa.add_argument("--family", choices=("E", *FINITE_WORKFLOWS), default="E")
    args = p.parse_args()
    if args.mode == "freeze":
        if args.backend == "cupy" and not args.trace_library:
            p.error("a CUDA campaign needs the built CUPTI trace library")
        if args.cuda_budget_screen and (args.backend != "cupy" or args.qualify_family != ["I"]):
            p.error("the budget screen currently supplies the physical CUDA pixel integration family")
        if args.cuda_budget_bytes is not None and args.cuda_budget_screen is None:
            p.error("--cuda-budget-bytes requires --cuda-budget-screen")
        args.manifest = args.manifest.resolve()
        freeze(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
