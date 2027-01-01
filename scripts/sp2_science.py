"""Seal and verify the actual installed SP2 scientific evidence before timing."""

import argparse
from csv import DictReader
from hashlib import file_digest
import json
import math
from pathlib import Path
import subprocess
import sys


BACKENDS = ("numpy", "cupy")
PRECHECKS = (
    "installed_cpu", "installed_gpu", "minimal", "cpu_suite", "gpu_suite", "analytical_cell",
    "independent_paths", "negative_controls", "fixture_migration", "angular_support", "extinction",
    "coherent_pixels", "coverage_and_aperture", "field_probes", "cache_safety", "cuda_memory",
    "publication_faults", "application_strips", "cpu_workers", "tutorials_cpu", "tutorials_gpu",
    "docs", "review_suite_cpu", "review_suite_gpu", "narrow_positive", "spin_alias", "yoneda_edge",
    "mixed_extinction", "termination_invariance", "repeat_sizing", "sparse_parity", "angle_parity",
    "combined_parity", "physical_pitches", "stream_scaling", "shape_bindings",
)
POST_WINDOW = {"cw_execution", "cw_promotion"}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def artifact(root, name):
    key = Path(name)
    path = (root/key).resolve(strict=True)
    if key.is_absolute() or not path.is_relative_to(root) or path.stat().st_size == 0:
        raise ValueError(f"invalid scientific evidence path {name}")
    return path


def packet_inputs(packet):
    manifest = (packet/"SHA256SUMS").read_text().splitlines()
    pinned = {name: digest for digest, name in (line.split("  ", 1) for line in manifest)}
    selection = {"tools/compare.py", "tools/window_check.py", "plans/cw_checks.json", "plans/required.json",
                 "plans/analytic.json", "plans/windows.json",
                 "plans/born_window_reference.json", "plans/dwba_window_reference.json",
                 "plans/film_window_reference.json", "plans/window_workloads.json", "reference/window/window.json",
                 "reference/connected/n1.json", "reference/connected/n4.json"}
    for name in selection:
        if sha(artifact(packet, name)) != pinned[name]:
            raise ValueError(f"changed pinned scientific input {name}")
    return [packet/"SHA256SUMS", *(packet/name for name in sorted(selection))]


def cmd(*args):
    process = subprocess.run([sys.executable, "-B", *map(str, args)], text=True, capture_output=True)
    if process.returncode:
        raise ValueError(f"independent scientific check failed: {process.stderr.strip()}")
    return process.stdout


def attest(packet, root, check_rows, revision, wheel, *, sealed=False):
    """Recompute the independent reference comparisons and bind the installed receipts."""
    inputs = packet_inputs(packet)
    current = read(root/"release.json")
    identity = dict(commit=revision, wheel_sha256=wheel)
    if (any(current[key] != value for key,value in identity.items())
            or current["packet_sha256"] != sha(packet/"SHA256SUMS")):
        raise ValueError("SP2 evidence identifies another release")
    window = set(read(packet/"plans/cw_checks.json")["checks"]) - POST_WINDOW
    if set(check_rows) != set(PRECHECKS) | window:
        raise ValueError("science gate requires the complete set of installed prequalification checks")
    files = set()
    for key,row in check_rows.items():
        if (row["id"]!=key or row["state"]!="passed" or not row["summary"].strip()
                or any(row[k]!=v for k,v in identity.items())):
            raise ValueError(f"missing accepted installed scientific control {key}")
        files.add(row["evidence"])
    scores = {}
    for backend in BACKENDS:
        cell = f"checks/cell-{backend}.json"
        before = f"checks/window-pre-{backend}.json"
        gates = f"checks/window-gates-{'pre-' if sealed else ''}{backend}.json"
        for name in (cell,before,gates):
            data = read(artifact(root,name))
            if data["backend"]!=backend or any(data[key]!=value for key,value in identity.items()):
                raise ValueError(f"wrong backend or wheel in {name}")
        files.update((cell,before,gates))
        reported = data["checks"]
        if not window <= reported.keys():
            raise ValueError(f"incomplete installed {backend} CW checks: {sorted(window - reported.keys())}")
        for key in window:
            row = reported[key]
            if (row["passed"] is not True or not row["summary"].strip()
                    or any(type(row[n]) is not int or row[n]<1 for n in ("positive_count","negative_count"))
                    or not row["metrics"] or any(type(n) not in (int,float) or not math.isfinite(n)
                                                 for n in row["metrics"].values())):
                raise ValueError(f"missing signed positive/adverse evidence for {backend} {key}")
            files.add(row["evidence"])
        exact = json.loads(cmd(packet/"tools/compare.py",backend,root/cell))
        limits = cmd(packet/"tools/window_check.py",f"pre-{backend}",root).splitlines()
        if len(exact)!=10 or len(limits)!=2 or any(" 41 arrays verified" not in line for line in limits):
            raise ValueError(f"incomplete independent reference comparisons for {backend}")
        scores[backend] = dict(analytical_relative_l2=exact, window_checks=limits)
    entries = {name: sha(artifact(root,name)) for name in sorted(files)}
    return scores, entries, inputs


def verify_science(path, packet, revision, wheel):
    """Refuse stale or incomplete evidence. Return the paths for the frozen input index."""
    path, packet = path.resolve(strict=True), packet.resolve(strict=True)
    sealed = read(path)
    if (sealed.get("format")!="SP2-installed-science-v1" or sealed.get("scientific_acceptance")!="passed"
            or sealed.get("commit")!=revision or sealed.get("wheel_sha256")!=wheel
            or sealed.get("packet_sha256")!=sha(packet/"SHA256SUMS")):
        raise ValueError("install and independently verify the exact SP2 candidate before qualification")
    root = path.parent
    scores, entries, inputs = attest(packet,root,sealed["checks"],revision,wheel,sealed=True)
    if scores!=sealed["independent"] or entries!=sealed["evidence"]:
        raise ValueError("sealed SP2 evidence differs from the current independent results")
    return [path, *inputs, *(artifact(root,name) for name in sealed["evidence"])]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("seal","verify"))
    p.add_argument("packet",type=Path)
    p.add_argument("proof",type=Path,help="immutable release science JSON in the return root")
    p.add_argument("--commit",required=True)
    p.add_argument("--wheel",required=True)
    args = p.parse_args()
    packet, proof = args.packet.resolve(strict=True), args.proof.resolve()
    if args.mode=="verify":
        verified = verify_science(proof,packet,args.commit,args.wheel)
        print(len(verified),"scientific inputs verified")
        return
    root = proof.parent
    with (root/"checks.csv").open(newline="") as stream:
        rows = list(DictReader(stream))
    if len({r["id"] for r in rows})!=len(rows):
        raise ValueError("duplicate scientific control identifier")
    needed = set(PRECHECKS) | (set(read(packet/"plans/cw_checks.json")["checks"]) - POST_WINDOW)
    checks = {row["id"]: row for row in rows if row["id"] in needed}
    scores, evidence, _ = attest(packet,root,checks,args.commit,args.wheel)
    for backend in BACKENDS:
        name = f"checks/window-gates-{backend}.json"
        snapshot = f"checks/window-gates-pre-{backend}.json"
        payload = artifact(root,name).read_bytes()
        target = root/snapshot
        if not target.exists():
            with target.open("xb") as stream:
                stream.write(payload)
        if sha(target)!=evidence[name]:
            raise ValueError(f"incompatible prequalification window ledger from {backend}")
        evidence[snapshot] = evidence.pop(name)
    sealed = dict(format="SP2-installed-science-v1", scientific_acceptance="passed", commit=args.commit,
                  wheel_sha256=args.wheel, packet_sha256=sha(packet/"SHA256SUMS"), checks=checks,
                  independent=scores, evidence=evidence)
    with proof.open("x") as stream:
        json.dump(sealed,stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
