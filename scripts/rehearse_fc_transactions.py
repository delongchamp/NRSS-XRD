"""Exercise isolated qualification recovery with fresh installed physical solves."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import mkdtemp
from time import monotonic, sleep

from NRSS_XRD import LayeredScattering
from NRSS_XRD.qualification import stable_digest
from NRSS_XRD.qualification_policy import score_scope
from NRSS_XRD.qualification_runner import FrozenCampaign
from NRSS_XRD.qualified_recipes import (
    publish_qualified_recipe, recover_qualified_recipes, restore_qualified_recipe,
)
from qualify_exact_jones import CASES, _case
from run_fc_qualification import get, put, sha


def paths(args):
    campaign = FrozenCampaign(args.manifest)
    plan = campaign.plan
    packet = Path(plan["data"])
    backend = plan["exact_jones"]["backend"]
    policy = Path(plan["fc"])/"inputs/cv/policy/gates.json"
    return campaign, packet, backend, policy


def replay(args, name, registry, token=None):
    _, packet, backend, policy = paths(args)
    folder = Path(mkdtemp(dir=args.output))/name
    env = os.environ.copy()
    env.pop("NRSS_XRD_QUALIFICATION_READBACK", None)
    if token:
        env["NRSS_XRD_QUALIFICATION_READBACK"] = token
    subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("qualify_exact_jones.py")),
                    str(packet), str(folder), str(policy), "--backend", backend, "--replay-case",
                    name, "--registry", str(registry)], env=env, check=True)
    return get(folder/"replay.json")


def scope_and_verify(args, name):
    _, packet, backend, _ = paths(args)
    maker = _case(packet, name, backend)
    solver, region = maker("compact")
    scope = solver.jones_recipe_scope(region, return_paths=True)

    def selected(path, *, reverse=False, workspace=None):
        plan, sample = maker("auto", registry=path, reverse=reverse)
        if workspace is not None:
            plan = LayeredScattering(plan.stack, plan.energy_eV, plan.k_in, plan.k_out, backend=backend,
                                     recipe="auto", recipe_registry=path, trial_workspace_bytes=workspace)
        plan.jones(sample, return_paths=True)
        plan.backend.synchronize()
        return plan.last_recipe

    return scope, selected


def publish(args, name, registry, *, fault=None):
    scope, _ = scope_and_verify(args, name)
    proof = dict(verified_gates="passed", plan_digest=stable_digest((name, "isolated drill")),
                 evidence_digest=sha(args.manifest), isolated_rehearsal=True)

    def check_published(path, token):
        if fault == "crash":
            os._exit(91)
        if fault == "failed readback":
            raise RuntimeError(fault)
        return replay(args, name, path, token)

    def stage(path):
        if fault == "allocation failure":
            raise MemoryError(fault)
        return replay(args, name, path)

    return publish_qualified_recipe(registry, scope=scope, recipe="compact", certificate=proof,
                                    verify=stage, verify_published=check_published)


def interrupt_runner(args):
    campaign, _, backend, _ = paths(args)
    root = args.output/"scheduler-interruption"
    root.mkdir()
    assert root.is_absolute()
    marker = root/"worker-started"
    program = ("from pathlib import Path; from time import sleep; import sys; "
               "Path(sys.argv[1]).write_text(str(Path.cwd())); sleep(3); Path('completed').write_text('complete')")
    fixture = dict(campaign.plan, activations=[], stages=[
        dict(id="worker-interruption", family="E", backend=backend, needs=[], environment={},
             argv=["-c", program, str(marker)], outputs=["completed"]),
    ])
    manifest = root/"manifest.json"
    put(manifest, fixture)
    command = [sys.executable, "-B", "-m", "NRSS_XRD.qualification_runner", "resume", str(manifest)]
    first = subprocess.Popen(command, stdout=subprocess.DEVNULL)
    deadline = monotonic()+20
    while not marker.exists() and first.poll() is None and monotonic() < deadline:
        sleep(.05)
    assert marker.exists(), "the installed worker must have acquired the inherited lock"
    first.send_signal(signal.SIGKILL)
    first.wait(timeout=10)
    before = FrozenCampaign(manifest).status()["worker-interruption"]["state"]
    assert before == "interrupted or failed"
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    reopened = FrozenCampaign(manifest)
    assert reopened.status()["worker-interruption"]["state"] == "verified"
    attempt_dirs = sorted(reopened.journal.glob("worker-interruption/attempt-*"))
    assert len(attempt_dirs) == 2
    assert all((path/"completed").read_text() == "complete" for path in attempt_dirs)
    assert not (attempt_dirs[0]/"receipt.json").exists() and (attempt_dirs[1]/"receipt.json").exists()
    return {"killed_exit": first.returncode, "attempt_0001": str(attempt_dirs[0]), "resumed": str(attempt_dirs[1])}


def main(args):
    campaign, _, backend, policy = paths(args)
    args.output.mkdir(mode=0o700)
    if args.child_crash:
        publish(args, args.child_crash, args.registry, fault="crash")
        raise AssertionError("the deliberate crash must terminate the child")
    primary, sibling = list(CASES)[:2]
    primary_scope, primary_route = scope_and_verify(args, primary)
    secondary_scope, other_route = scope_and_verify(args, sibling)
    active = args.output/"activated.json"
    report = {"backend": backend, "manifest_sha256": campaign.identity}
    first = publish(args, sibling, active)
    previous = active.read_bytes()
    report["unrelated_generation"] = first
    for fault, error in [("allocation failure", MemoryError), ("failed readback", RuntimeError)]:
        try:
            publish(args, primary, active, fault=fault)
        except error:
            assert active.read_bytes() == previous and other_route(active) == "compact"
            assert primary_route(active) == "direct"
        else:
            raise AssertionError(fault)
        report[fault] = "previous generation restored"
    denied = args.output/"readonly"
    denied.mkdir(mode=0o500)
    try:
        publish(args, primary, denied/"active.json")
    except PermissionError:
        assert not (denied/"active.json").exists()
        report["permission failure"] = "previous absence preserved"
    else:
        raise AssertionError("read-only registry unexpectedly changed")
    finally:
        denied.chmod(0o700)
    child = subprocess.run([sys.executable, "-B", __file__, str(args.manifest), str(args.output/"child"),
                            "--child-crash", primary, "--registry", str(active)], check=False)
    assert child.returncode == 91 and primary_route(active) == "direct" and other_route(active) == "direct"
    assert recover_qualified_recipes(active) and active.read_bytes() == previous and other_route(active) == "compact"
    report["crash after replacement"] = {"exit": child.returncode, "restored_sha256": sha(active)}
    with ThreadPoolExecutor(max_workers=2) as threads:
        results = [threads.submit(publish, args, primary, active) for _ in range(2)]
        errors = [future.exception() for future in results]
    assert sum(error is None for error in errors) == 1
    assert any(isinstance(error, ValueError) and "scope differs" in str(error) for error in errors)
    winner = results[errors.index(None)].result()
    assert primary_route(active) == other_route(active) == "compact"
    report["interleaved writers"] = winner
    assert primary_route(active, reverse=True) == primary_route(active, workspace=1*2**20) == "direct"
    assert primary_route(active) == "compact"
    proof = active.parent/f"proof-{winner['proof_sha256']}.json"
    saved = proof.read_bytes()
    proof.write_bytes(saved + b" ")
    assert primary_route(active) == "direct" and other_route(active) == "compact"
    proof.write_bytes(saved)
    report["corrupt proof"] = "affected scope fell back and unrelated scope remained active"
    generation = active.read_bytes()
    stale = get(active)
    stale["implementation"] = stable_digest("different installed wheel")
    active.write_text(json.dumps(stale))
    assert primary_route(active) == other_route(active) == "direct"
    active.write_bytes(generation)
    report["stale installation"] = "both scopes fell back"
    restore_qualified_recipe(active, primary_scope)
    assert active.read_bytes() == previous and other_route(active) == "compact"
    restore_qualified_recipe(active, secondary_scope)
    assert not active.exists() and primary_route(active) == other_route(active) == "direct"
    report["undo"] = "original absence restored"
    verified = get(campaign.root/"stages/score-replay-E/attempt-0001/result/proof.json")
    for label in ("missing weak channel", "missing device peak", "backend fallback"):
        if label == "missing device peak" and backend == "numpy":
            continue
        trial = deepcopy(verified["record"])
        case = next(iter(trial["sessions"][0]["cases"].values()))
        if label == "missing weak channel":
            case["errors"].pop("weak_scaled")
        elif label == "missing device peak":
            case["peaks"].pop("cuda_total")
        else:
            case["fallbacks"] = ["direct"]
        result = score_scope(verified["plan"], trial, get(policy))
        assert result["decision"] == "retain"
        report[label] = result
    report["interrupted scheduler"] = interrupt_runner(args)
    put(args.output/"fault-matrix.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--child-crash")
    parser.add_argument("--registry", type=Path)
    main(parser.parse_args())
