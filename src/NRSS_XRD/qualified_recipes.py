"""Recoverable per-build exact recipe publication and fail-closed readback."""

from base64 import b64decode, b64encode
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

_FORMAT = "layered-convergence-1"
_RECIPES = {"incident_reuse", "compact"}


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


def qualified_recipe(path, scope, record):
    """Accept one verified build-bound exact route and its local certificate."""
    from .qualification import package_code_digest

    path = Path(path)
    if _journal(path).exists() or record["format"] != _FORMAT or record["implementation"] != package_code_digest():
        return "direct"
    entry = record["active"][scope]
    if entry["recipe"] not in _RECIPES:
        return "direct"
    certificate = _evidence(path, entry["proof"])
    if (certificate["format"] != _FORMAT or certificate["scope"] != scope
            or certificate["implementation"] != record["implementation"]
            or certificate["recipe"] != entry["recipe"] or certificate["verified_gates"] != "passed"
            or not all(_valid_digest(certificate[k]) for k in ("plan_digest", "evidence_digest"))):
        return "direct"
    # A reader may open a pending generation just before crash recovery.
    # Confirm the entry still names the current on-disk generation.
    if json.loads(path.read_bytes()) != record or _journal(path).exists():
        return "direct"
    return entry["recipe"]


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


def publish_qualified_recipe(path, *, scope, recipe, certificate, verify):
    """Publish a replayed exact scope using verified local harness evidence.

    verify must check the supplied staged registry in a fresh interpreter
    and confirm the expected public route. Its return value is a readback
    receipt. The active path is hidden from dispatch throughout a transaction.
    """
    from .qualification import _locked, package_code_digest

    path = Path(path)
    if (recipe not in _RECIPES or not _valid_digest(scope) or certificate.get("verified_gates") != "passed"
            or not all(_valid_digest(certificate.get(k)) for k in ("plan_digest", "evidence_digest"))):
        raise ValueError("qualification proof and an exact scope are required")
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
        record["history"].append({"scope": scope, "previous": None if prior is None else b64encode(prior).decode()})
        record["active"][scope] = {"recipe": recipe, "proof": digest}
        generation = _canonical(record)
        with TemporaryDirectory(dir=path.parent) as tmp:
            stage = Path(tmp) / path.name
            _publish(stage.parent / receipt_name, proof)
            _publish(stage, generation)
            staged = verify(stage)
            if staged.get("observed_recipe") != recipe:
                raise ValueError("fresh staged replay selected the wrong recipe")
            _publish(path.parent / receipt_name, proof)
            journal = _journal(path)
            _publish(journal, _canonical({"before": None if prior is None else b64encode(prior).decode(),
                                          "after": _hash(generation)}))
            try:
                _publish(path, generation)
                if path.read_bytes() != generation:
                    raise ValueError("published registry differs from the replayed generation")
                _publish(stage, path.read_bytes())
                confirmed = verify(stage)
                if confirmed.get("observed_recipe") != recipe:
                    raise ValueError("fresh generation readback selected the wrong recipe")
                _publish(journal, None)
            except BaseException:
                _recover(path)
                raise
    return {"staged": staged, "readback": confirmed, "active_sha256": _hash(generation), "proof_sha256": digest}


def restore_qualified_recipe(path, scope):
    """Restore the exact bytes or absence preceding the latest activation."""
    from .qualification import _locked

    path = Path(path)
    with _locked(path):
        _recover(path)
        record = json.loads(path.read_bytes())
        last = record["history"][-1]
        if record["format"] != _FORMAT or last["scope"] != scope:
            raise ValueError("identify the most recent convergence activation")
        previous = last["previous"]
        _publish(path, None if previous is None else b64decode(previous, validate=True))
