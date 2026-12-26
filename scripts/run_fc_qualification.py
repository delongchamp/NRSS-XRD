"""Freeze and execute build-private continuation qualification using installed code."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
import sys

from NRSS_XRD import get_backend_info
from NRSS_XRD.qualification import package_code_digest, stable_digest
from NRSS_XRD.qualification_policy import paired_statistics, score_scope
from NRSS_XRD.qualification_runner import FAMILIES, SESSION_SEEDS, FrozenCampaign
from NRSS_XRD.qualified_recipes import publish_qualified_recipe
from qualify_exact_jones import ARMS, CASES, _case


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
               fc/"inputs/cv/policy/decision.py", e/"SOURCE.sha256", e/"reference/mcneill/P3HT_Dudenko.cif",
               e/"reference/mcneill/P3HT_Kayunkid.cif", e/"reference/gi/S_anomalous.csv",
               e/"reference/layer/optics.csv", e/"bulk/pgBTTT_GIRXRD/SHA256SUMS"]
    entries.extend(sorted(SCRIPTS.glob("*.py")))
    if args.trace_library:
        entries.append(args.trace_library.resolve())
    if args.release_science:
        entries.append(args.release_science.resolve())
    wheel_sha = sha(wheel)
    primary = next(iter(CASES))
    case_scopes = {}
    for name in CASES:
        calc, region = _case(e, name, backend)("direct")
        case_scopes[name] = calc.jones_recipe_scope(region, return_paths=True)
    scope = case_scopes[primary]
    caps = {"host_rss": 2*2**30}
    if backend == "cupy":
        caps.update(dict.fromkeys(("cuda_live", "cuda_reserved"), min(8*2**30, int(identity["initial_free_bytes"]*.65))))
        caps["cuda_total"] = 8*2**30
    stages = []
    def stage(family, name, script, command, outputs, *, needs=()):
        stages.append(dict(family=family, id=name, backend=backend, needs=list(needs),
                           argv=[str(SCRIPTS/script), *map(str, command)], outputs=list(outputs), environment=recorded))

    def jones(name, extra, outputs, *, needs=()):
        stage("E", name, "qualify_exact_jones.py", (e, "result", policy, "--backend", backend, *extra),
              ["result/"+name for name in outputs], needs=needs)

    jones("E-science", (), ["science.json", *[k+".npz" for k in CASES]])
    for seed in SESSION_SEEDS:
        jones(f"E-session-{seed}", ("--seed", seed), ["session.json", *[k+".npz" for k in CASES]], needs=["E-science"])
    memory_stages = []
    for name in CASES:
        for arm in range(2):
            identifier = f"E-memory-{name}-{arm}"
            memory_stages.append(identifier)
            options = ["--memory-case", name, "--memory-arm", arm]
            if backend == "cupy":
                options.extend(["--trace-library", args.trace_library.resolve()])
            jones(identifier, options, ["memory.json"], needs=["E-science"])
    if args.screen_all:
        for name in FAMILIES:
            if name == "E":
                continue
            stage(name, f"{name}-screen", "qualification_cases.py",
                  (e, "result", "--backend", backend, "--family", name, "--samples", 3),
                  ["result/screen.json", "result/arrays.npz"])
    mandatory = [stage["id"] for stage in stages]
    stage("E", "score-replay-E", Path(__file__).name, ("score", args.manifest.resolve()),
          ["result/decision.json", "result/proof.json"], needs=mandatory)
    plan = dict(family="E", scope=scope, revision=revision, build=wheel_sha, backend=backend,
                order_seeds=list(SESSION_SEEDS), policy=stable_digest(get(policy)), runtime=stable_digest(identity),
                workload=stable_digest(list(case_scopes.items())), observable="path Jones", precision="complex128",
                contract="exact", harmonic=False, explicit_sampling=False,
                boundary="prepared path Jones to synchronized host", baseline=ARMS[0], candidate=ARMS[1],
                cases={name: row[0] for name, row in CASES.items()}, memory_cap=caps)
    active = job/"qualified"/wheel_sha/backend/"active.json"
    put(args.manifest, dict(format=1, implementation=package_code_digest(), interpreter=sys.executable,
                            wheel_sha256=wheel_sha, inputs=[dict(path=str(x), sha256=sha(x)) for x in entries],
                            stages=stages, activations=[dict(registry=str(active.relative_to(job)), scope=scope)],
                            exact_jones=plan, environment_identity=identity, fc=str(fc), data=str(e),
                            execution="isolated rehearsal" if not args.release_science else "candidate qualification",
                            release_science=None if not args.release_science else str(args.release_science.resolve())))
    manifest = FrozenCampaign(args.manifest)
    print(json.dumps({"manifest": str(args.manifest), "sha256": manifest.identity, "stages": len(stages)}, indent=2))


def score(args):
    manifest = FrozenCampaign(args.manifest)
    backend = manifest.plan["exact_jones"]["backend"]
    plan = manifest.plan["exact_jones"]
    fc = Path(manifest.plan["fc"])
    policy = fc/"inputs/cv/policy/gates.json"
    here = Path.cwd()/"result"
    here.mkdir()
    previous = _attempt(manifest.root, "E-science")
    science = get(previous/"science.json")
    if any(row["metrics"][-1] for row in science["cases"]):
        raise ValueError("a required science row failed")
    sessions, stats = [], []
    for seed in SESSION_SEEDS:
        row = get(_attempt(manifest.root, f"E-session-{seed}")/"session.json")
        for name, case in row["cases"].items():
            arms = [get(_attempt(manifest.root, f"E-memory-{name}-{arm}")/"memory.json") for arm in range(2)]
            if [a["arm"] for a in arms] != list(ARMS) or any(a["case"] != name or a["backend"] != backend for a in arms):
                raise ValueError("dedicated peak measurement identity drift")
            case["peaks"] = {k: [a["peaks"][k] for a in arms] for k in plan["memory_cap"]}
            med, lower = paired_statistics([r["wall_ms"] for r in case["pairs"]])
            stats.append(dict(seed=seed, case=name, median=med, lower=lower))
        sessions.append(row)
    record = {k: plan[k] for k in ("runtime", "build", "workload", "boundary", "baseline", "candidate", "scope")}
    record.update(plan=stable_digest(plan), executed_backend=backend, sessions=sessions)
    proof = dict(plan=plan, record=record)
    target = here/"proof.json"
    put(target, proof)
    production = score_scope(plan, record, get(policy))
    check = subprocess.run([sys.executable, "-B", str(fc/"policy/recheck.py"), str(target)], capture_output=True, text=True)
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
        activation, = manifest.plan["activations"]
        registry = manifest.root/activation["registry"]
        root_env = os.environ.copy()
        receipts = []

        def replay(path, token=None):
            output = here/f"replay-{len(receipts):02}"
            env = root_env | ({"NRSS_XRD_QUALIFICATION_READBACK": token} if token is not None else {})
            command = [sys.executable, str(SCRIPTS/"qualify_exact_jones.py"), manifest.plan["data"], str(output),
                       str(policy), "--backend", backend, "--replay-case", next(iter(CASES)), "--registry", str(path)]
            subprocess.run(command, env=env, check=True)
            result = get(output/"replay.json")
            receipts.append(result)
            return result

        if not registry.exists():
            report["publication"] = publish_qualified_recipe(registry, scope=plan["scope"], recipe=plan["candidate"],
                    certificate=dict(verified_gates="passed", plan_digest=stable_digest(plan), evidence_digest=sha(target)),
                    verify=replay, verify_published=replay)
        else:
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
    af.add_argument("--screen-all", action="store_true")
    sa = actions.add_parser("score")
    sa.add_argument("manifest", type=Path)
    args = p.parse_args()
    if args.mode == "freeze":
        if args.backend == "cupy" and not args.trace_library:
            p.error("a CUDA campaign needs the built CUPTI trace library")
        args.manifest = args.manifest.resolve()
        freeze(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
