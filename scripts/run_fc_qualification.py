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
from NRSS_XRD.qualification_policy import adjudicate_scope, measured_cuda_envelope, paired_statistics, score_scope
from NRSS_XRD.qualification_runner import FAMILIES, SESSION_SEEDS, SP2_FAMILIES, FrozenCampaign
from NRSS_XRD.qualified_recipes import publish_qualified_recipe
from qualify_exact_jones import ARMS, CASES, _case
from qualify_finite_workflows import FAMILIES as FINITE_WORKFLOWS, ROLES, cases as finite_cases
from cuda_budget_device import make_budget
from sp2_science import verify_science


SCRIPTS = Path(__file__).resolve().parent
SCREEN_FAMILIES = tuple(f for f in FAMILIES if f not in {"E", "O1", "O2", "O3", *SP2_FAMILIES})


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


def _selected_tuning(path, budget, family):
    if path is None:
        if budget is not None and family in SP2_FAMILIES:
            from qualification_sp2_cases import default_cuda_tuning

            return default_cuda_tuning(family)
        return None if budget is None else {}
    workspace = get(path)
    if (budget is None or workspace.get("family", "I") != family
            or workspace["budget"]["device_uuid"] != budget["device_uuid"]):
        raise ValueError("screen and qualification require the same family and physical CUDA device")
    selected = workspace["selected"]
    if selected is None:
        raise ValueError("the requested tuning screen did not find a viable configuration")
    candidates = [row for row in workspace["rows"] if row["tuning"] == selected
                  and row.get("arm") == workspace.get("candidate_arm", "compact_batch")
                  and row["screen"]["eligibility_arms_executed"]
                  and row["peak"].get("cuda_total", budget["budget_bytes"]+1) <= budget["budget_bytes"]]
    if {row["guard"] for row in candidates} != {0, 1, 2}:
        raise ValueError("the selected tuning needs measured peaks for every role")
    return selected


def freeze(args):
    job = args.manifest.resolve().parent
    backend, e = args.backend, args.packet.resolve()
    fc, wheel, source = args.fc.resolve(), args.wheel.resolve(), args.source.resolve()
    hardening = args.hardening.resolve() if args.hardening else None
    sp2 = args.sp2.resolve() if args.sp2 else None
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"], text=True).strip():
        raise ValueError("freeze the committed source")
    wheel_sha = sha(wheel)
    science = None
    science_inputs = []
    if sp2 is not None:
        if args.release_science is None:
            raise ValueError("SP2 qualification requires sealed installed science")
        science_inputs = verify_science(args.release_science, sp2, revision, wheel_sha)
        science = sha(args.release_science)
    policy = fc/"inputs/cv/policy/gates.json"
    recorded = _environment(backend)
    budget = make_budget(recorded["CUDA_VISIBLE_DEVICES"], args.cuda_budget_bytes, version=2) if backend == "cupy" else None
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
    entries = [wheel, source/"uv.lock", policy, fc/"SHA256SUMS", fc/"policy/recheck.py",
               fc/"inputs/cv/policy/decision.py", e/"SOURCE.sha256"]
    for line in (e/"SOURCE.sha256").read_text().splitlines():
        _, relative = line.split("  ", 1)
        parts = Path(relative).parts
        if parts[0] == "reference" or parts[:3] in (
                ("bulk", "pgBTTT_GIRXRD", "audit"), ("bulk", "pgBTTT_GIRXRD", "tables")):
            entries.append(e/relative)
    entries.extend(sorted(SCRIPTS.glob("*.py")))
    entries.append(SCRIPTS/"cuda_allocation_trace.c")
    if hardening is not None:
        entries.extend((hardening/"SHA256SUMS", hardening/"plans"/"oop.json", hardening/"plans"/"five.json", *sorted(
            (hardening/"plans"/"oop-inputs").glob("*.json"),
        )))
    if args.trace_library:
        entries.append(args.trace_library.resolve())
    if args.release_science:
        entries.append(args.release_science.resolve())
    boundary = get(args.mandatory) if args.mandatory else {}
    if args.mandatory:
        entries.append(args.mandatory.resolve())
    if sp2 is not None:
        entries.extend((sp2/"SHA256SUMS", sp2/"plans"/"window_workloads.json"))
        entries.extend(science_inputs)
    primary = next(iter(CASES))
    case_scopes = {}
    for name in (CASES if args.qualify_e else ()):
        calc, region = _case(e, name, backend)("direct")
        case_scopes[name] = calc.jones_recipe_scope(region, return_paths=True)
    scope = case_scopes.get(primary)
    tree = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD^{tree}"], text=True).strip()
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

    if args.qualify_e:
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
    screens = set(SCREEN_FAMILIES if args.screen_all else args.screen_family or [])
    for name in (family for family in FAMILIES if family in screens and family != "E"):
        stage(name, f"{name}-screen", "qualification_cases.py",
              (e, "result", "--backend", backend, "--family", name, "--samples", 3),
              ["result/screen.json", "result/arrays.npz"])
    if args.qualify_e:
        mandatory = [stage["id"] for stage in stages if stage["family"] == "E"]
        stage("E", "score-replay-E", Path(__file__).name, ("score", args.manifest.resolve()),
              ["result/decision.json", "result/proof.json"], needs=mandatory)
    plan = dict(family="E", scope=scope, revision=revision, tree=tree, build=wheel_sha, backend=backend,
                order_seeds=list(SESSION_SEEDS), policy=stable_digest(get(policy)), runtime=stable_digest(identity),
                workload=stable_digest(list(case_scopes.items())), observable="path Jones", precision="complex128",
                contract="exact", harmonic=False, explicit_sampling=False,
                boundary="prepared path Jones to synchronized host", baseline=ARMS[0], candidate=ARMS[1],
                cases={name: row[0] for name, row in CASES.items()}, memory_cap=caps)
    if science is not None:
        plan["release_science_sha256"] = science
    active = job/"qualified"/wheel_sha/backend/"active.json"
    registry = str(active.relative_to(job))
    activations = ([dict(registry=registry, scope=scope, family="E", point_id="E", score="score-replay-E")]
                   if args.qualify_e else [])
    workflows = {}
    by_nominee = {}
    compact_guards = {}
    nominees = [dict(family=family, nominee="default",
                     tuning_screen=args.cuda_budget_screen if family == "I" else None)
                for family in args.qualify_family or []]
    for path in args.contender or ():
        path = path.resolve()
        entries.append(path)
        nominee = get(path)
        if (not isinstance(nominee, dict) or not nominee.keys() <= {
                "family", "nominee", "order", "tuning_screen", "variant", "compact_guard_for", "pole_widths"}
                or nominee["family"] not in FINITE_WORKFLOWS or type(nominee["nominee"]) is not str
                or not nominee["nominee"].strip()):
            raise ValueError("invalid contender definition")
        if nominee.get("tuning_screen") is not None:
            nominee["tuning_screen"] = (path.parent/nominee["tuning_screen"]).resolve()
        nominees.append(nominee)
    nominees.sort(key=lambda row: "compact_guard_for" in row)
    for nominee in nominees:
        family = nominee["family"]
        parent = None
        if "compact_guard_for" in nominee:
            name = nominee["compact_guard_for"]
            if family != "ET" or name not in by_nominee or name in compact_guards:
                raise ValueError("a compact guard needs one earlier publishable ET parent")
            parent = workflows[by_nominee[name]]
        screen_path = nominee.get("tuning_screen")
        if screen_path is not None:
            screen_path = screen_path.resolve()
            entries.append(screen_path)
        tuning = _selected_tuning(screen_path, budget, family)
        variant = nominee.get("variant")
        if variant is not None:
            from qualification_oop_cases import O3_EDIT_VARIANTS

            choices = {"ET": ("joint", "small"), "O3": O3_EDIT_VARIANTS}
            if type(variant) is not str or variant not in choices.get(family, ()):
                raise ValueError(f"unsupported physical variant for {family}")
        pole_widths = nominee.get("pole_widths")
        if pole_widths is not None and (family != "O1" or not isinstance(pole_widths, list) or len(pole_widths) != 2
                                        or any(type(n) is not int or n <= 0 for n in pole_widths)):
            raise ValueError("pole_widths must give positive widths for both O1 recipes")
        sample = finite_cases(family, backend, e, cuda_tuning=tuning, hardening=hardening, variant=variant,
                              pole_widths=pole_widths, sp2=sp2)
        names = list(sample)
        if "order" in nominee:
            names = nominee["order"]
            if not isinstance(names, list) or len(names) != len(sample) or set(names) != set(sample):
                raise ValueError("contender must order all workload roles exactly once")
        elif family == "B" and args.born_primary_reflections:
            # The independent 257-reflection scope can qualify separately from the 401-energy screen.
            names[:2] = reversed(names[:2])
        point_scopes = {name: case.scope for name, case in sample.items()}
        primary_scope = point_scopes[names[0]]
        baseline, candidate = sample[names[0]].names
        if parent is not None:
            baseline = "compact"
            if (parent["family"] != family or parent["variant"] != variant or parent["candidate"] != candidate
                    or parent["point_scopes"] != point_scopes or parent["ordered_cases"] != names
                    or parent.get("cuda_tuning", {}) != (tuning or {})):
                raise ValueError("compact guard and parent must use identical requests and candidate settings")
        point_id = f"{backend}.{family}." + stable_digest({
            "scope": primary_scope, "roles": names, "baseline": baseline, "candidate": candidate,
            "contract": "exact", "nominee": nominee["nominee"],
        })
        if point_id in workflows or (parent is None and any(point["scope"] == primary_scope for point in activations)):
            raise ValueError("duplicate contender or overlapping primary scope")
        workflows[point_id] = {
            **plan, "family": family, "scope": primary_scope, "point_scopes": point_scopes,
            "point_id": point_id, "ordered_cases": names, "variant": variant,
            "nominee": nominee["nominee"],
            "workload": stable_digest(list(point_scopes.items())),
            "boundary": "complete finite request through synchronized host",
            "observable": {"B": "signed tensor amplitudes", "M": "ordered signed species power",
                           "R": "signed projected powers and mean Jones",
                           "H": "ordered finite-population edit powers", "I": "physical pixel integrals",
                           "W": "scan detector counts and fixed/moving peak areas",
                           "O1": "one weighted OOP power request", "O2": "ordered distributions at fixed polarization",
                           "O3": "ordered distribution by coherency power array",
                           "ET": "ordered energy and orientation-resolved detector powers"}.get(family),
            "cases": dict(zip(names, ROLES, strict=True)), "baseline": baseline,
            "candidate": candidate, "harmonic": family in ("R", "O1", "O2", "O3"),
        }
        if family in ("O1", "O2", "O3"):
            spec, = [row for row in get(hardening/"plans"/"oop.json")
                     if row["backend"] == backend and row["family"] == family]
            input_key = "canonical_inputs_sha256" if variant is not None else "physical_inputs_sha256"
            if any(row.context[input_key] != spec["physical_inputs_sha256"] for row in sample.values()):
                raise ValueError("OOP case identity differs from the physical contract")
            if names != list(spec["cases"]) or (baseline, candidate) != (spec["baseline"], spec["candidate"]):
                raise ValueError("OOP route or role order changed")
            workflows[point_id].update({k: v for k, v in spec.items() if k != "id"})
            if variant is not None:
                inputs = {name: case.context["physical_inputs_sha256"] for name, case in sample.items()}
                workflows[point_id].update(canonical_inputs_sha256=spec["physical_inputs_sha256"],
                                           physical_inputs_sha256=stable_digest(inputs), variant_inputs=inputs)
            workflows[point_id]["harmonic"] = True
            if pole_widths is not None:
                workflows[point_id]["pole_widths"] = pole_widths
        if family in SP2_FAMILIES:
            physical = {case.context["physical_inputs_sha256"] for case in sample.values()}
            if len(physical) != 1 or nominee["nominee"] not in boundary:
                raise ValueError("freeze the complete common physical descriptor and pinned SP2 point")
            descriptor = sample[names[0]].context["physical_descriptor"]
            fields = ("boundary", "observable", "harmonic")
            point = workflows[point_id]
            point.update({field: boundary[nominee["nominee"]][field] for field in fields})
            point.update(physical_inputs_sha256=physical.pop(), physical_descriptor=descriptor,
                         role_digests={name: case.context["role_sha256"] for name,case in sample.items()})
            if family.startswith("C"):
                from export_sp2_windows import input_hash

                point.update(cw_descriptor_sha256=sha(sp2/"plans"/"window_workloads.json"),
                             cw_inputs_sha256=input_hash(sp2), cw_case_sha256=point["role_digests"])
        if budget:
            provision = dict(budget=budget, family=family, peak_bytes=budget["budget_bytes"],
                             required_free_bytes=budget["budget_bytes"],tuning=tuning)
            validate_cuda_envelope(provision)
            workflows[point_id].update(cuda_memory_budget=budget,cuda_provisional_envelope=provision,
                                     cuda_tuning=tuning)
        key = parent["nominee"] if parent is not None else nominee["nominee"]
        if key in boundary:
            frozen = {k: v for k, v in boundary[key].items() if k not in {"prior_proof_sha256", "compact_guard"}}
            if parent is not None:
                if not boundary[key]["compact_guard"]:
                    raise ValueError(f"{key} has no required compact guard")
                frozen["baseline"] = "compact"
            if any(workflows[point_id].get(k) != v for k, v in frozen.items()):
                raise ValueError(f"the production request changed a pinned field for {key}")
        score_id = f"score-{point_id}"
        if parent is None:
            if family == "ET":
                if nominee["nominee"] in by_nominee:
                    raise ValueError("each ET parent requires a distinct nominee name")
                by_nominee[nominee["nominee"]] = point_id
            activations.append(dict(registry=registry, scope=primary_scope, family=family, point_id=point_id, score=score_id))
        else:
            compact_guards[parent["nominee"]] = point_id
            workflows[point_id]["guard_for"] = parent["point_id"]
            parent["compact_guard_point_id"] = point_id
            publishable, = [item for item in activations if item["point_id"] == parent["point_id"]]
            publishable["guard"] = point_id
            publishable["guard_score"] = score_id
        cli = (args.manifest.resolve(), "result", "--family", family, "--point", point_id)
        dependencies = []
        for seed in SESSION_SEEDS:
            sid = f"{point_id}-session-{seed}"
            stage(family, sid, "qualify_finite_workflows.py", (*cli, "--seed", seed),
                  ["result/session.json", *[f"result/{name}.npz" for name in names]])
            dependencies.append(sid)
        for name in names:
            for arm in range(2):
                mid = f"{point_id}-memory-{name}-{arm}"
                options = ("--trace-library", args.trace_library.resolve()) if args.trace_library else ()
                outputs = ["result/memory.json"]
                if budget:
                    outputs.extend(("result/trace/peaks.json","result/trace/device.csv"))
                stage(family, mid, "qualify_finite_workflows.py",
                      (*cli, "--case", name, "--arm", arm, *options), outputs)
                dependencies.append(mid)
        stage(family, score_id, Path(__file__).name,
              ("score", args.manifest.resolve(), "--family", family, "--point", point_id),
              ["result/decision.json", "result/proof.json"], needs=dependencies)
    if args.release_science:
        for nominee in by_nominee:
            if boundary.get(nominee, {}).get("compact_guard") and nominee not in compact_guards:
                raise ValueError(f"{nominee} needs its frozen compact guard")
        for item in activations:
            item["activation"] = f"activate-{item['point_id']}"
            stage(item["family"], item["activation"], Path(__file__).name,
                  ("activate", args.manifest.resolve(), "--family", item["family"], "--point", item["point_id"]),
                  ["result/publication.json"], needs=[item["score"], *([item["guard_score"]] if "guard_score" in item else [])])
    job.mkdir()
    put(args.manifest, dict(format=1, implementation=package_code_digest(), interpreter=sys.executable,
                            revision=revision, tree=tree,
                            wheel_sha256=wheel_sha, inputs=[dict(path=str(x), sha256=sha(x)) for x in dict.fromkeys(entries)],
                            stages=stages, activations=activations, workflows=workflows,
                            exact_jones=plan if args.qualify_e else None, environment_identity=identity, fc=str(fc), data=str(e),
                            hardening=None if hardening is None else str(hardening), sp2=None if sp2 is None else str(sp2),
                            execution="isolated rehearsal" if not args.release_science else "candidate qualification",
                            release_science=None if not args.release_science else str(args.release_science.resolve())))
    manifest = FrozenCampaign(args.manifest)
    print(json.dumps({"manifest": str(args.manifest), "sha256": manifest.identity, "stages": len(stages)}, indent=2))


def score(args):
    manifest = FrozenCampaign(args.manifest)
    family = args.family
    point_id = args.point or family
    plan = manifest.plan["exact_jones"] if family == "E" else manifest.plan["workflows"][point_id]
    if plan["family"] != family:
        raise ValueError("point does not belong to the requested family")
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
    raw_traces, output_arrays = {}, []
    for seed in SESSION_SEEDS:
        session_dir = _attempt(manifest.root, f"{point_id}-session-{seed}")
        row = get(session_dir/"session.json")
        for name, case in row["cases"].items():
            if family != "E":
                array_file = session_dir/f"{name}.npz"
                case["output_array_sha256"] = sha(array_file)
                output_arrays.append(dict(seed=seed, case=name, path=str(array_file),
                                          sha256=case["output_array_sha256"]))
            arm_dirs = [_attempt(manifest.root, f"{point_id}-memory-{name}-{arm}") for arm in range(2)]
            arms = [get(directory/"memory.json") for directory in arm_dirs]
            if [a["arm"] for a in arms] != labels or any(a["case"] != name or a["backend"] != backend for a in arms):
                raise ValueError("dedicated peak measurement identity drift")
            case["fallbacks"].extend([["memory", arm["arm"], seen]
                                      for arm in arms for seen in arm.get("observed", []) if seen != arm["arm"]])
            case["peaks"] = {k: [a["peaks"][k] for a in arms] for k in plan["memory_cap"]}
            if budget:
                case["cuda_accounting"] = [arm.get("cuda_accounting") for arm in arms]
                sources = []
                for directory, arm in zip(arm_dirs, arms, strict=True):
                    trace_path = directory/"trace"
                    receipt = dict(mode="shared_dedicated_attempt", receipt=sha(directory/"memory.json"),
                                   peaks_sha256=sha(trace_path/"peaks.json"), device_sha256=sha(trace_path/"device.csv"))
                    raw_traces[receipt["receipt"]] = dict(trace=get(trace_path/"peaks.json"), evidence=receipt,
                                                         device_csv=(trace_path/"device.csv").read_text(),
                                                         process=arm.get("process"))
                    sources.append(receipt)
                case["cuda_peak_source"] = sources
            med, lower = paired_statistics([r["wall_ms"] for r in case["pairs"]])
            stats.append(dict(seed=seed, case=name, median=med, lower=lower))
        sessions.append(row)
    record = {k: plan[k] for k in ("runtime", "build", "workload", "boundary", "baseline", "candidate", "scope")}
    if "physical_inputs_sha256" in plan:
        record["physical_inputs_sha256"] = plan["physical_inputs_sha256"]
    for key in ("cw_descriptor_sha256", "cw_inputs_sha256", "cw_case_sha256"):
        if key in plan:
            record[key] = plan[key]
    record.update(plan=stable_digest(plan), executed_backend=backend, sessions=sessions)
    if budget and budget["format"] == "cuda-initial-free-v2":
        record["cuda_peak_traces"] = raw_traces
        try:
            record["cuda_memory_envelope"] = measured_cuda_envelope(plan, record)
        except (ArithmeticError, KeyError, TypeError, ValueError):
            pass  # The adjudicators retain invalid measurement records with their evidence.
    proof = dict(plan=plan, record=record, frozen_policy=get(policy))
    target = here/"proof.json"
    put(target, proof)
    if family == "E":
        production = score_scope(plan, record, get(policy))
        checker = [str(fc/"policy/recheck.py"), str(target)]
    else:
        put(here/"output-arrays.json", output_arrays)
        production = adjudicate_scope(plan, record, get(policy))
        checker = independent_command(target, policy, manifest)
    independent = get_independent(checker)
    if (production["decision"] != independent["decision"]
            or production.get("stats") != independent.get("stats")
            or production.get("gates") != independent.get("gates")):
        raise RuntimeError("independent policy disagrees with the installed scorer")
    report = dict(production=production, independent=independent, all_pair_statistics=stats,
                  scope=plan["scope"], execution=manifest.plan["execution"])
    put(here/"decision.json", report)
    print(production)


def get_independent(command):
    completed = subprocess.run([sys.executable, "-B", *command], capture_output=True, text=True)
    if completed.returncode not in (0, 2):
        raise RuntimeError(completed.stderr)
    return json.loads(completed.stdout)


def independent_command(proof, policy, manifest):
    command = [str(SCRIPTS/"recheck_cuda_budget.py"), str(proof), str(policy), "--all-gates",
               "--arrays", str(proof.parent/"output-arrays.json")]
    if manifest.plan.get("sp2"):
        command.extend(("--sp2", manifest.plan["sp2"], "--release-science", manifest.plan["release_science"]))
    return command


def activate(args):
    manifest = FrozenCampaign(args.manifest)
    family, point_id = args.family, args.point
    activation, = [item for item in manifest.plan["activations"] if item["point_id"] == point_id]
    results = _attempt(manifest.root, activation["score"])
    report = get(results/"decision.json")
    here = Path.cwd()/"result"
    here.mkdir()
    target = results/"proof.json"
    proof = get(target)
    plan = manifest.plan["exact_jones"] if family == "E" else manifest.plan["workflows"][point_id]
    record = proof["record"]
    if proof["plan"] != plan or plan["family"] != family or report["scope"] != plan["scope"]:
        raise ValueError("scored proof does not identify the activation request")
    budget, backend = plan.get("cuda_memory_budget"), plan["backend"]
    fc = Path(manifest.plan["fc"])
    policy = fc/"inputs/cv/policy/gates.json"
    audited = (score_scope if family == "E" else adjudicate_scope)(plan, record, get(policy))
    checker = (independent_command(target, policy, manifest) if family != "E" else [str(fc/"policy/recheck.py"), str(target)])
    checked = get_independent(checker)
    if audited != report["production"] or checked != report["independent"] or audited["decision"] != checked["decision"]:
        raise ValueError("activation requires two consistent adjudications of the exact proof")
    guard_bytes = None
    guard_passed = True
    if "guard" in activation:
        control = _attempt(manifest.root, activation["guard_score"])
        guard_file = control/"proof.json"
        guard_bytes = guard_file.read_bytes()
        guard = json.loads(guard_bytes)
        guard_plan = manifest.plan["workflows"][activation["guard"]]
        guard_report = get(control/"decision.json")
        if guard["plan"] != guard_plan or guard_plan.get("guard_for") != point_id:
            raise ValueError("compact guard no longer identifies its frozen parent")
        guard_review = adjudicate_scope(guard_plan, guard["record"], get(policy))
        guard_check = get_independent(independent_command(guard_file, policy, manifest))
        if (guard_review != guard_report["production"] or guard_check != guard_report["independent"]
                or guard_review["decision"] != guard_check["decision"]):
            raise ValueError("compact guard adjudication disagrees")
        guard_passed = guard_review["decision"] == "numeric_pass"
        report["compact_guard"] = {"proof_sha256": sha(guard_file), "decision": guard_review["decision"]}
        report["joint_eligibility"] = {
            "runner": audited["decision"] == "numeric_pass" and guard_passed,
            "independent": checked["decision"] == guard_check["decision"] == "numeric_pass",
        }
    gate = Path(manifest.plan["release_science"])
    written = get(gate)
    if written["wheel_sha256"] != plan["build"] or written["scientific_acceptance"] != "passed":
        raise ValueError("publish only a scientifically accepted wheel")
    if manifest.plan.get("sp2") and sha(gate) != plan.get("release_science_sha256"):
        raise ValueError("publication requires the SP2 evidence used for the matched timing")
    activation, = [item for item in manifest.plan["activations"] if item.get("point_id", item["family"]) == point_id]
    registry = manifest.root/activation["registry"]
    root_env = os.environ.copy()
    receipts = []
    primary_case, = [name for name, role in plan["cases"].items() if role == "primary"]
    primary_cases = [row["cases"][primary_case] for row in record["sessions"]]

    def replay(path, token=None, *, retained=False):
        output = here/f"replay-{len(receipts):02}"
        env = root_env | ({"NRSS_XRD_QUALIFICATION_READBACK": token} if token is not None else {})
        if family == "E":
            command = [sys.executable, str(SCRIPTS/"qualify_exact_jones.py"), manifest.plan["data"], str(output),
                       str(policy), "--backend", backend, "--replay-case", next(iter(CASES)), "--registry", str(path)]
        else:
            command = [sys.executable, str(SCRIPTS/"qualify_finite_workflows.py"), str(manifest.manifest), str(output),
                       "--family", family, "--point", point_id, "--case", primary_case]
            if path is not None:
                command.extend(("--registry", str(path)))
            if retained:
                command.append("--retained")
            if budget and family in ("I", "W") and not retained:
                limits = [max(case["peaks"]["cuda_reserved"][i] for case in primary_cases) for i in (0, 1)]
                if limits[0]*2 < limits[1]:
                    command.extend(("--fallback-pool-limit", str(2*limits[0])))
        subprocess.run(command, env=env, check=True)
        result = get(output/"replay.json")
        limits = dict(get(policy)["ceilings"]["exact"])
        if plan["harmonic"]:
            limits.update(get(policy)["harmonic_identity"])
        if result["scientific_errors"].keys() != limits.keys() or any(
                not 0 <= value <= limits[key] for key, value in result["scientific_errors"].items()):
            raise ValueError("fresh automatic replay exceeded scientific bounds")
        receipts.append(result)
        return result

    active = get(registry)["active"].get(plan["scope"]) if registry.exists() else None
    if audited["decision"] != "numeric_pass" or not guard_passed:
        if active is not None:
            raise ValueError("ineligible scope present in the private registry")
        retained = None if family == "E" else replay(registry if registry.exists() else None, retained=True)
        put(here/"publication.json", dict(state="incumbent retained", fresh_active_readback=retained, **report))
        return
    if active is None:
        certificate = dict(verified_gates="passed",plan_digest=stable_digest(plan),evidence_digest=sha(target))
        if budget:
            envelope = measured_cuda_envelope(plan, record)
            validate_cuda_envelope(envelope)
            certificate["cuda_memory"] = report["cuda_memory_envelope"] = envelope
        report["publication"] = publish_qualified_recipe(registry, scope=plan["scope"], recipe=plan["candidate"],
                certificate=certificate,
                verify=replay, verify_published=replay, evidence=target.read_bytes(), guard_evidence=guard_bytes)
    else:
        proof_path = registry.parent/f"proof-{active['proof']}.json"
        evidence = get(proof_path)
        if (sha(proof_path) != active["proof"] or evidence["plan_digest"] != stable_digest(plan)
                or evidence["evidence_digest"] != sha(target) or active["recipe"] != plan["candidate"]
                or evidence.get("guard_digest") != report.get("compact_guard", {}).get("proof_sha256")):
            raise ValueError("existing activation differs from the verified proof")
        if budget:
            report["cuda_memory_envelope"] = evidence["cuda_memory"]
        report["publication"] = {"reopened_existing": replay(registry)}
    report["fresh_active_readback"] = replay(registry)
    put(here/"publication.json", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="mode", required=True)
    af = actions.add_parser("freeze")
    af.add_argument("manifest", type=Path)
    af.add_argument("--backend", required=True, choices=("numpy", "cupy"))
    for name in ("packet", "fc", "wheel", "source"):
        af.add_argument("--"+name, type=Path, required=True)
    af.add_argument("--trace-library", type=Path)
    af.add_argument("--hardening", type=Path)
    af.add_argument("--sp2", type=Path, help="verified SP2 packet for fixed-angle and coherence window scopes")
    af.add_argument("--release-science", type=Path)
    af.add_argument("--mandatory", type=Path, help="verify the canonical public workload definitions")
    screen = af.add_mutually_exclusive_group()
    screen.add_argument("--screen-all", action="store_true")
    screen.add_argument("--screen-family", action="append", choices=SCREEN_FAMILIES)
    af.add_argument("--qualify-family", action="append", choices=FINITE_WORKFLOWS)
    af.add_argument("--contender", action="append", type=Path, help="A JSON definition for one exact contender")
    af.add_argument("--qualify-e", action="store_true", help="Include the optional CPU exact Jones control")
    af.add_argument("--cuda-budget-screen", type=Path, help="Select a measured tuning under the initial-free CUDA policy")
    af.add_argument("--cuda-budget-bytes", type=int, help="Override the default budget of 80 percent of initially free VRAM")
    af.add_argument("--born-primary-reflections", action="store_true",
                    help="place the 257-reflection Born workload first and guard it with the dense energy scan")
    sa = actions.add_parser("score")
    sa.add_argument("manifest", type=Path)
    sa.add_argument("--family", choices=("E", *FINITE_WORKFLOWS), default="E")
    sa.add_argument("--point")
    ac = actions.add_parser("activate")
    ac.add_argument("manifest", type=Path)
    ac.add_argument("--family", choices=("E", *FINITE_WORKFLOWS), required=True)
    ac.add_argument("--point", required=True)
    args = p.parse_args()
    if args.mode == "freeze":
        if args.backend == "cupy" and not args.trace_library:
            p.error("a CUDA campaign needs the built CUPTI trace library")
        if args.cuda_budget_screen and (args.backend != "cupy" or "I" not in (args.qualify_family or [])):
            p.error("--cuda-budget-screen attaches a screen to the default CUDA I point")
        if args.backend == "numpy" and args.cuda_budget_bytes is not None:
            p.error("--cuda-budget-bytes applies to CUDA")
        if args.backend != "numpy" and args.qualify_e:
            p.error("the optional Jones control currently requires NumPy")
        args.manifest = args.manifest.resolve()
        freeze(args)
    elif args.mode == "score":
        score(args)
    else:
        activate(args)


if __name__ == "__main__":
    main()
