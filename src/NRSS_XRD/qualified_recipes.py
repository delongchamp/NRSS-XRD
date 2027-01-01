"""Recoverable per-build exact recipe publication and fail-closed readback."""

from base64 import b64decode, b64encode
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
from secrets import token_hex
from tempfile import NamedTemporaryFile, TemporaryDirectory

_FORMAT = "layered-convergence-1"
_LAYERED = frozenset({"incident_reuse", "compact", "compact_fused"})
_RECIPES = _LAYERED | {"matmul", "harmonic", "angular_gram", "compact_batch", "species_broadcast",
                       "oop_blocked", "oop_power", "oop_gram", "spectral_batch", "pose_reuse",
                       "sparse_harmonics", "joint_strip", "box_fast", "gaussian_fast", "exponential_fast",
                       "path_fast", "window_prepared", "termination_batch"}


def _canonical(record):
    return (json.dumps(record, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


def _hash(data):
    return sha256(data).hexdigest()


def _sync(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish(path, data):
    if data is None:
        path.unlink(missing_ok=True)
    else:
        with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            staged = Path(temp.name)
            try:
                temp.write(data)
                temp.flush()
                os.fsync(temp.fileno())
                os.replace(staged, path)
            finally:
                staged.unlink(missing_ok=True)
    _sync(path.parent)


def _journal(path):
    return path.with_name(path.name + ".transaction")


def _valid_digest(digest):
    return isinstance(digest, str) and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)


def _evidence(path, digest):
    if not _valid_digest(digest):
        raise ValueError("invalid certificate digest")
    content = (path.parent / f"proof-{digest}.json").read_bytes()
    if _hash(content) != digest:
        raise ValueError("qualification certificate digest mismatch")
    return json.loads(content)


@lru_cache(maxsize=256)
def _verify_raw_proof(path, digest, identity):
    from .qualification import stable_digest

    payload = path.read_bytes()
    if _hash(payload) != digest:
        raise ValueError("raw qualification evidence digest mismatch")
    proof = json.loads(payload)
    plan = proof["plan"]
    if proof["record"]["plan"] != stable_digest(plan):
        raise ValueError("raw evidence records a different plan")
    if "frozen_policy" in proof:
        from .qualification_policy import score_scope

        if score_scope(plan, proof["record"], proof["frozen_policy"])["decision"] != "numeric_pass":
            raise ValueError("raw qualification evidence failed its frozen policy")
    return stable_digest(plan), plan["scope"], plan["candidate"], plan.get("build"), plan.get("compact_guard_point_id")


@lru_cache(maxsize=256)
def _verify_compact_guard(path, digest, identity, parent_path, parent_digest):
    from .qualification import stable_digest

    payload = path.read_bytes()
    if _hash(payload) != digest:
        raise ValueError("compact guard proof digest mismatch")
    recorded = json.loads(payload)
    guard = recorded["plan"]
    full = parent_path.read_bytes()
    if _hash(full) != parent_digest:
        raise ValueError("parent proof changed during guard lookup")
    parent_proof = json.loads(full)
    parent = parent_proof["plan"]
    shared = ("revision", "tree", "scope", "backend", "build", "policy", "runtime", "workload",
              "ordered_cases", "cases", "point_scopes", "cuda_memory_budget", "cuda_tuning",
              "family", "variant", "observable", "boundary", "contract", "precision", "candidate")
    if (parent["family"] != "ET" or parent["baseline"] != "direct" or guard["baseline"] != "compact"
            or guard["point_id"] != parent["compact_guard_point_id"] or guard["guard_for"] != parent["point_id"]
            or recorded["record"]["plan"] != stable_digest(guard)
            or any(guard.get(key) != parent.get(key) for key in shared)):
        raise ValueError("compact guard does not identify the parent scientific request")
    if "frozen_policy" in parent_proof:
        from .qualification_policy import score_scope

        rules = parent_proof["frozen_policy"]
        if (recorded.get("frozen_policy") != rules
                or score_scope(guard, recorded["record"], rules)["decision"] != "numeric_pass"):
            raise ValueError("compact guard failed its frozen policy")


def _check_raw_proof(path, certificate):
    location = path.parent/f"evidence-{certificate['evidence_digest']}.json"
    stat = location.stat()
    identity = stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
    actual = _verify_raw_proof(location, certificate["evidence_digest"], identity)
    from .qualification import installed_wheel_digest

    if (actual[:3] != (certificate["plan_digest"], certificate["scope"], certificate["recipe"])
            or actual[3] is not None and actual[3] != installed_wheel_digest()):
        raise ValueError("raw qualification evidence does not match its certificate")
    guard = certificate.get("guard_digest")
    if actual[4] is not None or guard is not None:
        if actual[4] is None or not _valid_digest(guard):
            raise ValueError("published ET selection requires its compact guard evidence")
        path = path.parent/f"guard-{guard}.json"
        stat = path.stat()
        identity = stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
        _verify_compact_guard(path, guard, identity, location, certificate["evidence_digest"])


def _readable_generation(path):
    journal = _journal(path)
    if not journal.exists():
        return True
    token = os.getenv("NRSS_XRD_QUALIFICATION_READBACK")
    if not token:
        return False
    transaction = json.loads(journal.read_bytes())
    return (token == transaction.get("readback_token") and str(path.resolve()) == transaction["path"]
            and _hash(path.read_bytes()) == transaction["after"])


def qualified_recipe(path, scope, record, *, allowed=_LAYERED, default="direct", medium=None, tuning=None,
                     cuda_family=None, cuda_ceilings=None, cuda_admission=None):
    """Accept one verified build-bound exact route and its local certificate."""
    from .qualification import package_code_digest

    path = Path(path)
    if not _readable_generation(path) or record["format"] != _FORMAT or record["implementation"] != package_code_digest():
        return default
    entry = record["active"][scope]
    if entry["recipe"] not in allowed:
        return default
    certificate = _evidence(path, entry["proof"])
    status = certificate["verified_gates"]
    if status == "provisional":
        location = os.getenv("NRSS_XRD_QUALIFICATION_STAGE")
        if (location is None or path.parent.resolve() != Path(location).resolve()
                or certificate.get("provisional_directory") != str(path.parent.resolve())):
            return default
    elif status != "passed":
        return default
    if (certificate["format"] != _FORMAT or certificate["scope"] != scope
            or certificate["implementation"] != record["implementation"]
            or certificate["recipe"] != entry["recipe"]
            or not all(_valid_digest(certificate[k]) for k in ("plan_digest", "evidence_digest"))):
        return default
    if certificate.get("raw_evidence") is True:
        _check_raw_proof(path, certificate)
    # A reader may open a pending generation just before crash recovery.
    # Confirm the entry still names the current on-disk generation.
    if json.loads(path.read_bytes()) != record or not _readable_generation(path):
        return default
    envelope = certificate.get("cuda_memory")
    if envelope is not None:
        from .cuda_memory import cuda_budget_eligible

        if tuning is None or not cuda_budget_eligible(envelope, medium, family=cuda_family, ceilings=cuda_ceilings):
            return default
        tuning.update(envelope["tuning"])
        if cuda_admission is not None:
            cuda_admission.update(envelope)
    return entry["recipe"]


def read_workflow_recipe(path, scope, *, allowed, default, medium=None, tuning=None, cuda_family=None,
                         cuda_ceilings=None, cuda_admission=None):
    """Read an exact certificate for a specific public observable."""
    if path is not None:
        try:
            record = json.loads(Path(path).read_bytes())
            return qualified_recipe(path, scope, record, allowed=allowed, default=default, medium=medium, tuning=tuning,
                                    cuda_family=cuda_family, cuda_ceilings=cuda_ceilings, cuda_admission=cuda_admission)
        except (OSError, UnicodeError, AttributeError, TypeError, KeyError, ValueError):
            pass
    return default


def stage_qualified_recipes(directory, entries, *, plan_digest, evidence_digest, cuda_memory=None):
    """Create a provisional registry for public dispatch timing in a fresh private directory."""
    from .qualification import package_code_digest

    if not entries or not all(_valid_digest(scope) and recipe in _RECIPES for scope, recipe in entries.items()):
        raise ValueError("provisional entries require approved recipes and exact scopes")
    if not all(_valid_digest(x) for x in (plan_digest, evidence_digest)):
        raise ValueError("staging requires frozen plan and science digests")
    if cuda_memory is not None:
        from .cuda_memory import validate_cuda_envelope

        if set(cuda_memory) != set(entries):
            raise ValueError("memory envelopes must cover all staged scopes")
        for envelope in cuda_memory.values():
            validate_cuda_envelope(envelope)
    directory = Path(directory).resolve()
    directory.mkdir(mode=0o700)
    implementation = package_code_digest()
    active = {}
    for scope, recipe in entries.items():
        certificate = {
            "format": _FORMAT, "scope": scope, "recipe": recipe, "implementation": implementation,
            "verified_gates": "provisional", "provisional_directory": str(directory),
            "plan_digest": plan_digest, "evidence_digest": evidence_digest,
        }
        if cuda_memory is not None:
            certificate["cuda_memory"] = cuda_memory[scope]
        proof = _canonical(certificate)
        digest = _hash(proof)
        _publish(directory / f"proof-{digest}.json", proof)
        active[scope] = {"recipe": recipe, "proof": digest}
    path = directory / "active.json"
    _publish(path, _canonical({"format": _FORMAT, "implementation": implementation, "active": active, "history": []}))
    return path


def _previous(path):
    return path.read_bytes() if path.exists() else None


def _recover(path):
    journal = _journal(path)
    if not journal.exists():
        return False
    snapshot = json.loads(journal.read_bytes())
    before = None if snapshot["before"] is None else b64decode(snapshot["before"], validate=True)
    after = snapshot["after"]
    current = _previous(path)
    current_hash = None if current is None else _hash(current)
    if current_hash not in (after, None if before is None else _hash(before)):
        raise ValueError("registry changed outside the recorded transaction")
    _publish(path, before)
    _publish(journal, None)
    return True


def recover_qualified_recipes(path):
    """Restore the exact previous generation after an interrupted transaction."""
    from .qualification import _locked

    path = Path(path)
    with _locked(path):
        return _recover(path)


def publish_qualified_recipe(path, *, scope, recipe, certificate, verify, verify_published=None, evidence=None,
                             guard_evidence=None):
    """Publish a replayed exact scope using verified local harness evidence.

    verify must check the supplied staged registry in a fresh interpreter
    and confirm the expected public route. Its return value is a readback
    receipt. An optional verify_published(path, token) checks the actual path
    in a fresh interpreter with NRSS_XRD_QUALIFICATION_READBACK set to token.
    Other readers fail closed while the transaction is in progress.
    Guarded selections also require their frozen compact comparison.
    """
    from .qualification import _locked, package_code_digest

    path = Path(path)
    if "cuda_memory" in certificate:
        from .cuda_memory import validate_cuda_envelope

        validate_cuda_envelope(certificate["cuda_memory"])
    if (recipe not in _RECIPES or not _valid_digest(scope) or certificate.get("verified_gates") != "passed"
            or not all(_valid_digest(certificate.get(k)) for k in ("plan_digest", "evidence_digest"))):
        raise ValueError("qualification proof and an exact scope are required")
    if evidence is not None:
        if _hash(evidence) != certificate["evidence_digest"]:
            raise ValueError("publication evidence digest mismatch")
        certificate = {**certificate, "raw_evidence": True}
    if guard_evidence is not None:
        if evidence is None:
            raise ValueError("a guard requires the parent raw proof")
        certificate = {**certificate, "guard_digest": _hash(guard_evidence)}
    implementation = package_code_digest()
    proof = _canonical({**certificate, "format": _FORMAT, "scope": scope,
                        "recipe": recipe, "implementation": implementation})
    digest = _hash(proof)
    receipt_name = f"proof-{digest}.json"
    base = {"format": _FORMAT, "implementation": implementation, "active": {}, "history": []}

    with _locked(path):
        _recover(path)
        prior = _previous(path)
        record = base if prior is None else json.loads(prior)
        if record["format"] != _FORMAT or record["implementation"] != implementation or scope in record["active"]:
            raise ValueError("active registry generation or scope differs")
        record["history"].append({"scope": scope, "proof": digest, "created_registry": prior is None})
        record["active"][scope] = {"recipe": recipe, "proof": digest}
        generation = _canonical(record)
        with TemporaryDirectory(dir=path.parent) as tmp:
            stage = Path(tmp) / path.name
            _publish(stage.parent / receipt_name, proof)
            if evidence is not None:
                name = f"evidence-{certificate['evidence_digest']}.json"
                _publish(stage.parent / name, evidence)
                if guard_evidence is not None:
                    _publish(stage.parent / f"guard-{certificate['guard_digest']}.json", guard_evidence)
                _check_raw_proof(stage, json.loads(proof))
            for other in record["active"].values():
                other_digest = other["proof"]
                if other_digest != digest:
                    other_certificate = _evidence(path, other_digest)
                    name = f"proof-{other_digest}.json"
                    _publish(stage.parent / name, (path.parent / name).read_bytes())
                    if other_certificate.get("raw_evidence") is True:
                        name = f"evidence-{other_certificate['evidence_digest']}.json"
                        _publish(stage.parent / name, (path.parent / name).read_bytes())
                    if "guard_digest" in other_certificate:
                        name = f"guard-{other_certificate['guard_digest']}.json"
                        _publish(stage.parent / name, (path.parent / name).read_bytes())
            _publish(stage, generation)
            staged = verify(stage)
            if staged.get("observed_recipe") != recipe:
                raise ValueError("fresh staged replay selected the wrong recipe")
            _publish(path.parent / receipt_name, proof)
            if evidence is not None:
                _publish(path.parent / f"evidence-{certificate['evidence_digest']}.json", evidence)
            if guard_evidence is not None:
                _publish(path.parent / f"guard-{certificate['guard_digest']}.json", guard_evidence)
            journal = _journal(path)
            token = token_hex(32)
            _publish(journal, _canonical({"before": None if prior is None else b64encode(prior).decode(),
                                          "after": _hash(generation), "path": str(path.resolve()),
                                          "readback_token": token}))
            try:
                _publish(path, generation)
                if path.read_bytes() != generation:
                    raise ValueError("published registry differs from the replayed generation")
                if verify_published is None:
                    _publish(stage, path.read_bytes())
                    confirmed = verify(stage)
                else:
                    confirmed = verify_published(path, token)
                if confirmed.get("observed_recipe") != recipe:
                    raise ValueError("fresh generation readback selected the wrong recipe")
                _publish(journal, None)
            except BaseException:
                _recover(path)
                raise
    return {"staged": staged, "readback": confirmed, "active_sha256": _hash(generation), "proof_sha256": digest}


def restore_qualified_recipe(path, scope, *, expected_proof=None):
    """Remove the owned activation and leave other live scopes in place."""
    from .qualification import _locked

    path = Path(path)
    with _locked(path):
        _recover(path)
        record = json.loads(path.read_bytes())
        if record["format"] != _FORMAT:
            raise ValueError("cannot restore a different registry format")
        history = record["history"]
        if expected_proof is None:
            if not history or history[-1]["scope"] != scope:
                raise ValueError("identify the most recent convergence activation")
            index = len(history)-1
        else:
            found = [i for i, entry in enumerate(history) if entry["scope"] == scope
                     and entry.get("proof") == expected_proof]
            if len(found) != 1 or record["active"].get(scope, {}).get("proof") != expected_proof:
                raise ValueError("registry activation is no longer owned by this proof")
            index, = found
        entry = history[index]
        if "previous" in entry:
            previous = entry["previous"]
            _publish(path, None if previous is None else b64decode(previous, validate=True))
            return
        if record["active"][scope]["proof"] != entry["proof"]:
            raise ValueError("registry activation changed since publication")
        del record["active"][scope]
        del history[index]
        if entry["created_registry"] and history:
            history[0]["created_registry"] = True
        remove_file = entry["created_registry"] and not history and not record["active"]
        _publish(path, None if remove_file else _canonical(record))
