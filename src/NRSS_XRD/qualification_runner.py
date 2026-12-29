"""Run and verify a frozen qualification campaign with durable stage receipts."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from zipfile import ZipFile

from .qualification import _locked, installed_wheel_digest, package_code_digest, stable_digest
from .qualified_recipes import _canonical, _publish, _sync, recover_qualified_recipes, restore_qualified_recipe


SP2_FAMILIES = ("ANGLE", "SPARSE", "JOINT", "CBOX", "CGAU", "CEXP", "CDWB", "CEDIT", "CMIX")
FAMILIES = ("B", "M", "R", "E", "S", "H", "P172", "P075", "T", "I", "W", "O1", "O2", "O3", "ET", *SP2_FAMILIES)
SESSION_SEEDS = (672413, 913987)
ROLES = {"primary", "held_out", "sentinel"}


def _file_digest(path):
    with Path(path).open("rb") as stream:
        from hashlib import file_digest

        return file_digest(stream, "sha256").hexdigest()


def paired_order(seed, case_id):
    """Return a reproducible eight-AB/eight-BA sequence for one case."""
    order = ["AB"]*8 + ["BA"]*8
    random.Random(f"{seed}|{case_id}").shuffle(order)
    return order


def validate_sessions(sessions, cases, backend, namespace="", *, check_peaks=True):
    """Require clean sessions, exact case order and all recorded resource peaks."""
    if len(sessions) != len(SESSION_SEEDS) or {case["role"] for case in cases} != ROLES:
        raise ValueError("qualification requires two sessions with all roles")
    names = [case["id"] for case in cases]
    if len(names) != len(set(names)):
        raise ValueError("duplicate qualification case")
    seen_pairs = set()
    for seed, session in zip(SESSION_SEEDS, sessions, strict=True):
        if session["seed"] != seed or list(session["cases"]) != names:
            raise ValueError("session seed or ordered case list changed")
        for name, case in session["cases"].items():
            if [p["order"] for p in case["pairs"]] != paired_order(seed, name):
                raise ValueError(f"paired order changed for {name}")
            if len(case["warmups"]) != 2 or any(type(n) is not int or n < 3 for n in case["warmups"]):
                raise ValueError(f"fewer than three warmups per arm for {name}")
            if check_peaks:
                categories = ["host_rss"] if backend == "numpy" else ["host_rss", "cuda_live", "cuda_reserved", "cuda_total"]
                for category in categories:
                    peaks = case["peaks"].get(category)
                    if not isinstance(peaks, list) or len(peaks) != 2 or any(type(n) is not int or n <= 0 for n in peaks):
                        raise ValueError(f"missing or invalid {category} peaks for {name}")
                if backend == "cupy":
                    peaks = case["peaks"]
                    for live, reserved, total in zip(peaks["cuda_live"], peaks["cuda_reserved"], peaks["cuda_total"], strict=True):
                        if not live <= reserved <= total:
                            raise ValueError(f"invalid CUDA peak hierarchy for {name}")
            for index, pair in enumerate(case["pairs"]):
                identifier = pair["id"]
                if identifier != f"{namespace}{seed}/{name}/{index}" or identifier in seen_pairs:
                    raise ValueError("duplicate or invalid pair ID")
                seen_pairs.add(identifier)


class FrozenCampaign:
    """Bind a dependency graph to a private job, installed wheel and evidence."""

    def __init__(self, manifest):
        self.manifest = Path(manifest).resolve(strict=True)
        self.root = self.manifest.parent
        payload = self.manifest.read_bytes()
        self.identity = sha256(payload).hexdigest()
        self.plan = json.loads(payload)
        if self.plan["format"] != 1 or self.plan["implementation"] != package_code_digest():
            raise ValueError("manifest does not match the installed implementation")
        if os.path.abspath(self.plan["interpreter"]) != os.path.abspath(sys.executable):
            raise ValueError("manifest uses another interpreter")
        self.verify_inputs()
        self._verify_installed()
        runtime = self.plan.get("environment_identity")
        if runtime is not None and (runtime["affinity"] != sorted(os.sched_getaffinity(0))
                or any(os.environ.get(key) != value for key, value in runtime["environment"].items())):
            raise ValueError("interpreter affinity or frozen runtime environment changed")
        self.stages = {}
        for stage in self.plan["stages"]:
            name = stage["id"]
            if (Path(name).name != name or name in ("", ".", "..") or name in self.stages
                    or not set(stage["needs"]).issubset(self.stages) or stage["family"] not in FAMILIES
                    or stage["backend"] not in ("numpy", "cupy")):
                raise ValueError(f"invalid stage, unseen dependency or family for {name}")
            if (not isinstance(stage["argv"], list) or not stage["argv"]
                    or not all(type(value) is str for value in stage["argv"])):
                raise ValueError(f"declare the exact argument list for {name}")
            if not stage["outputs"] or len(set(stage["outputs"])) != len(stage["outputs"]):
                raise ValueError(f"declare the evidence files for {name}")
            reserved = {"stdout.log", "stderr.log", "receipt.json", "start.json", "running.json"}
            if any(Path(p).is_absolute() or ".." in Path(p).parts or p in reserved for p in stage["outputs"]):
                raise ValueError(f"evidence paths must be relative to the stage attempt for {name}")
            self.stages[name] = stage
        self.journal = self.root / "stages"

    def verify_inputs(self):
        """Revalidate the frozen file identities without creating a receipt."""
        if _file_digest(self.manifest) != self.identity:
            raise ValueError("manifest changed during the campaign")
        for item in self.plan["inputs"]:
            path = Path(item["path"])
            if not path.is_absolute() or _file_digest(path) != item["sha256"]:
                raise ValueError(f"frozen input changed: {path}")
        wheel = self.plan["wheel_sha256"]
        if sum(x["sha256"] == wheel and x["path"].endswith(".whl") for x in self.plan["inputs"]) != 1:
            raise ValueError("include the one installed wheel in frozen inputs")

    def _verify_installed(self):
        wheel = next(x["path"] for x in self.plan["inputs"]
                     if x["sha256"] == self.plan["wheel_sha256"] and x["path"].endswith(".whl"))
        if self.plan.get("revision") and installed_wheel_digest() != self.plan["wheel_sha256"]:
            raise ValueError("installed wheel origin does not match the immutable wheel")
        package = Path(__file__).resolve().parent.parent
        with ZipFile(wheel) as archive:
            installed = [name for name in archive.namelist() if not name.endswith("/") and (
                name.startswith("NRSS_XRD/") or name.endswith((".dist-info/METADATA", ".dist-info/WHEEL")))]
            if not installed or any(_file_digest(package/name) != sha256(archive.read(name)).hexdigest()
                                    for name in installed):
                raise ValueError("installed files do not match the frozen wheel")

    def _record(self, stage, dependencies):
        path = self.journal / stage["id"] / "current.json"
        if not path.exists():
            return None
        try:
            record = json.loads(path.read_bytes())
            if (record["manifest_sha256"] != self.identity or record["stage_sha256"] != stable_digest(stage)
                    or record["dependencies"] != dependencies or record["exit"] != 0
                    or type(record["attempt"]) is not int or record["attempt"] < 1):
                return None
            attempt = path.parent / f"attempt-{record['attempt']:04d}"
            expected = {"stdout.log", "stderr.log", *stage["outputs"]}
            if set(record["evidence"]) != expected or any(
                not (attempt / name).resolve().is_relative_to(attempt) or
                _file_digest(attempt / name) != digest for name, digest in record["evidence"].items()
            ):
                return None
            if record != json.loads((attempt / "receipt.json").read_bytes()):
                return None
            return record
        except (OSError, UnicodeError, TypeError, KeyError, ValueError):
            return None

    def status(self):
        """Return current, stale and outstanding stages without writing anything."""
        records = {}
        for name, stage in self.stages.items():
            needs = stage["needs"]
            record = None
            if all(records[needed]["state"] == "verified" for needed in needs):
                record = self._record(stage, {needed: records[needed]["sha256"] for needed in needs})
            if record is not None:
                records[name] = {"state": "verified", "sha256": stable_digest(record)}
            else:
                root = self.journal / name
                state = "stale" if (root / "current.json").exists() else "pending"
                if state == "pending" and any(root.glob("attempt-*")):
                    state = "interrupted or failed"
                records[name] = {"state": state}
        return records

    def _run_stage(self, stage, dependencies, lock_fd):
        root = self.journal / stage["id"]
        root.mkdir(parents=True, exist_ok=True)
        attempts = [int(path.name.split("-")[1]) for path in root.glob("attempt-*")]
        number = max(attempts, default=0) + 1
        attempt = root / f"attempt-{number:04d}"
        attempt.mkdir()
        _sync(root)
        environment = os.environ | stage["environment"]
        environment.pop("PYTHONPATH", None)
        environment.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
        command = [sys.executable, *stage["argv"]]
        started = datetime.now(timezone.utc).isoformat()
        identity = {
            "state": "started", "attempt": number, "interpreter": sys.executable, "utc_started": started,
            "manifest_sha256": self.identity, "stage_sha256": stable_digest(stage),
            "dependencies": dependencies, "command": command,
        }
        _publish(attempt / "start.json", _canonical(identity))
        with (attempt / "stdout.log").open("xb") as output, (attempt / "stderr.log").open("xb") as error:
            # The inherited lock keeps another scheduler from running this
            # stage while the worker still runs after a coordinator crash.
            child = subprocess.Popen(command, cwd=attempt, env=environment, stdout=output, stderr=error,
                                     pass_fds=(lock_fd,))
            _publish(attempt / "running.json", _canonical({"pid": child.pid, "utc_started": started}))
            exit_code = child.wait()
            for stream in (output, error):
                stream.flush()
                os.fsync(stream.fileno())
        evidence = {}
        for name in ("stdout.log", "stderr.log", *stage["outputs"]):
            path = attempt / name
            if path.is_file() and path.resolve().is_relative_to(attempt):
                with path.open("rb") as stream:
                    os.fsync(stream.fileno())
                evidence[name] = _file_digest(path)
        receipt = identity | {"state": "finished", "exit": exit_code, "evidence": evidence,
                              "utc_finished": datetime.now(timezone.utc).isoformat()}
        _publish(attempt / "receipt.json", _canonical(receipt))
        if exit_code or not set(stage["outputs"]).issubset(evidence):
            raise RuntimeError(f"stage {stage['id']} exit {exit_code} or missing evidence in {attempt}")
        self.verify_inputs()
        _publish(root / "current.json", _canonical(receipt))
        return receipt

    def resume(self):
        """Verify all completed stages and execute the earliest eligible new stage."""
        with _locked(self.root / "campaign") as lock_fd:
            records = {}
            if self.plan.get("release_science"):
                for path in {self._registry(item) for item in self.plan["activations"]}:
                    if path.parent.exists():
                        recover_qualified_recipes(path)
            for name, stage in self.stages.items():
                self.verify_inputs()
                if any(needed not in records for needed in stage["needs"]):
                    continue
                dependencies = {needed: records[needed] for needed in stage["needs"]}
                record = self._record(stage, dependencies)
                if record is None:
                    try:
                        record = self._run_stage(stage, dependencies, lock_fd)
                    except RuntimeError as error:
                        print(str(error), file=sys.stderr, flush=True)
                        continue
                records[name] = stable_digest(record)
        return self.status()

    def _registry(self, item):
        path = (self.root / item["registry"]).resolve()
        private = self.root / "qualified" / self.plan["wheel_sha256"]
        if not path.is_relative_to(private):
            raise ValueError("activation registry is outside this build namespace")
        return path

    def _undo_locked(self):
        checked = set()
        owned = {}
        for item in self.plan["activations"]:
            path = self._registry(item)
            if path not in checked and path.parent.exists():
                recover_qualified_recipes(path)
                checked.add(path)
            owned.setdefault(path, {})[item["scope"]] = item
        for path, scopes in owned.items():
            if not path.exists():
                continue
            record = json.loads(path.read_bytes())
            for event in reversed(record["history"]):
                item = scopes.get(event["scope"])
                if item is None:
                    continue
                directory = self.journal / item.get("score", f"score-replay-{item['family']}")
                current = directory / "current.json"
                candidates = ([directory/f"attempt-{json.loads(current.read_bytes())['attempt']:04d}"]
                              if current.exists() else sorted(directory.glob("attempt-*"), reverse=True))
                if item["scope"] not in record["active"]:
                    continue
                proof = record["active"][item["scope"]]["proof"]
                certificate = path.parent/f"proof-{proof}.json"
                if _file_digest(certificate) != proof:
                    raise ValueError("cannot restore a changed activation certificate")
                evidence = json.loads(certificate.read_bytes())["evidence_digest"]
                matches = [attempt for attempt in candidates if (attempt/"result"/"proof.json").is_file()
                           and _file_digest(attempt/"result"/"proof.json") == evidence]
                if not matches:
                    continue
                restore_qualified_recipe(path, item["scope"], expected_proof=event.get("proof"))
                if "activation" in item:
                    directory = self.journal/item["activation"]
                    current = directory/"current.json"
                if current.exists():
                    attempt = json.loads(current.read_bytes())["attempt"]
                    os.replace(current, directory/f"rolled-back-{attempt:04d}.json")
                    _sync(directory)

    def undo(self):
        """Restore the latest privately activated scopes in declared reverse order."""
        with _locked(self.root / "campaign"):
            self._undo_locked()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("resume", "status", "audit", "undo"))
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args(argv)
    campaign = FrozenCampaign(args.manifest)
    if args.mode == "undo":
        campaign.undo()
    status = campaign.resume() if args.mode == "resume" else campaign.status()
    print(json.dumps(status, indent=2))
    if args.mode in ("audit", "resume") and any(item["state"] != "verified" for item in status.values()):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
