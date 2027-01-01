"""Local experimental dispatch bound to verified build, environment and inputs."""

from contextlib import contextmanager
from functools import lru_cache
from hashlib import file_digest, sha256
from importlib.metadata import distribution, version
import json
from math import isfinite
import os
from pathlib import Path
import platform
import sys
import tempfile
from urllib.parse import unquote, urlsplit

import numpy as np

from .backends import get_backend_info


REGISTRY_FORMAT = 1


def stable_digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@lru_cache(maxsize=1)
def package_code_digest():
    """Fingerprint the exact installed Python implementation for dispatch."""
    package = Path(__file__).resolve().parent
    return stable_digest({file.relative_to(package).as_posix(): sha256(file.read_bytes()).hexdigest() for file in package.rglob("*.py")})


@lru_cache(maxsize=1)
def numpy_configuration():
    """Identify the compiled NumPy and BLAS implementation."""
    return stable_digest(np.show_config(mode="dicts"))


@lru_cache(maxsize=1)
def installed_wheel_digest():
    """Return a digest only for a verifiable local installed wheel origin."""
    package = distribution("NRSS-XRD")
    try:
        source = json.loads(package.read_text("direct_url.json") or "{}")
        location = urlsplit(source["url"])
        if location.scheme == "file" and not location.netloc and location.path.endswith(".whl"):
            with Path(unquote(location.path)).open("rb") as stream:
                return file_digest(stream, "sha256").hexdigest()
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return None


@lru_cache(maxsize=1)
def _installed_identity():
    package = distribution("NRSS-XRD")
    record = package.read_text("RECORD")
    metadata = package.read_text("METADATA")
    return stable_digest({"version": package.version, "record": record, "metadata": metadata,
                          "wheel_sha256": installed_wheel_digest()})


def recipe_scope(backend, options, observable, geometry, response):
    """Identify one predeclared NumPy or CUDA workload in the current process."""
    device = options["device"]
    hardware = get_backend_info(backend, device=device)
    hardware.update(node=platform.node(), machine=platform.machine(), system=platform.platform())
    if hasattr(os, "sched_getaffinity"):
        hardware["cpu_affinity"] = sorted(os.sched_getaffinity(0))
    if backend == "cupy":
        hardware["CUDA_VISIBLE_DEVICES"] = os.getenv("CUDA_VISIBLE_DEVICES")
    threads = {name: os.getenv(name) for name in (
        "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "MKL_DYNAMIC", "BLIS_NUM_THREADS", "NPY_DISABLE_CPU_FEATURES",
    )}
    return stable_digest({
        "format": REGISTRY_FORMAT, "implementation": package_code_digest(), "python": platform.python_version(),
        "interpreter": sys.executable, "installation": _installed_identity(), "scipy": version("scipy"),
        "hardware": hardware, "numpy_configuration": numpy_configuration(), "threads": threads,
        "precision": options["precision"], "workspace_bytes": options["workspace_bytes"],
        "phase_cache": options["phase_cache"], "observable": observable, "geometry": geometry, "response": response,
    })


def selected_contraction(path, scope):
    """Return the allowlisted contraction for a matching verified scope."""
    try:
        record = json.loads(Path(path).read_text())
        active = record["active"]
        if record["format"] == REGISTRY_FORMAT and active.get(scope) == "matmul":
            return "matmul"
        if record["format"] != REGISTRY_FORMAT:
            from .qualified_recipes import qualified_recipe

            return qualified_recipe(path, scope, record, allowed={"matmul"}, default="einsum")
    except (OSError, UnicodeError, AttributeError, TypeError, KeyError, ValueError):
        pass
    return "einsum"


@contextmanager
def _locked(path):
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(path.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield lock.fileno()


def _replace(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as temporary:
        name = Path(temporary.name)
        try:
            json.dump(value, temporary, allow_nan=False, indent=2)
            temporary.flush()
            os.fsync(temporary.fileno())
            os.replace(name, path)
        finally:
            name.unlink(missing_ok=True)


def activate_contractions(path, scopes, evidence, verify):
    """Verify the proposed selection through a staged registry before publication.

    ``verify`` runs public API checks with the staged file. A failed check,
    interruption or stale scope leaves the previous active file intact.
    Selectors only recognize the reviewed matrix multiplication recipe.
    """
    path = Path(path)
    scopes = tuple(scopes)
    if not scopes or any(len(scope) != 64 or any(ch not in "0123456789abcdef" for ch in scope) for scope in scopes):
        raise ValueError("provide verified dispatch scopes")
    with _locked(path):
        previous = json.loads(path.read_text()) if path.exists() else {"format": REGISTRY_FORMAT, "active": {}, "history": []}
        if previous["format"] != REGISTRY_FORMAT or any(scope in previous["active"] for scope in scopes):
            raise ValueError("registry version or incumbent has changed")
        pending = {"format": REGISTRY_FORMAT, "active": previous["active"] | dict.fromkeys(scopes, "matmul"),
                   "history": previous["history"] + [{"previous": previous["active"], "evidence": evidence}]}
        with tempfile.TemporaryDirectory(dir=path.parent) as staging:
            staged = Path(staging) / path.name
            _replace(staged, pending)
            checks = verify(staged)
            _replace(path, pending)
            return checks


def restore_contractions(path):
    """Restore the immediately preceding recipes in an existing local registry."""
    path = Path(path)
    with _locked(path):
        record = json.loads(path.read_text())
        if record["format"] != REGISTRY_FORMAT or not record["history"]:
            raise ValueError("no verified registry activation to restore")
        entry = record["history"].pop()
        record["active"] = entry["previous"]
        _replace(path, record)


LAYERED_REGISTRY_FORMAT = "layered-jones-1"
_LAYERED_RECIPES = ("incident_reuse", "compact")


def _finite_measurement(value, *, positive=False):
    return type(value) in (int, float) and isfinite(value) and (value > 0 if positive else value >= 0)


def selected_layered_recipe(path, scope):
    """Read a previously qualified recipe for one exact layered Jones scope."""
    try:
        record = json.loads(Path(path).read_text())
        if record["format"] == LAYERED_REGISTRY_FORMAT:
            recipe = record["active"].get(scope)
            if recipe in _LAYERED_RECIPES:
                return recipe
        else:
            from .qualified_recipes import qualified_recipe

            return qualified_recipe(path, scope, record)
    except (OSError, UnicodeError, AttributeError, TypeError, KeyError, ValueError):
        pass
    return "direct"


def activate_layered_recipe(path, scope, decision, verify):
    """Publish a qualified scope only after the staged public replay succeeds.

    The callback must run and check the staged solver, then return the
    observed recipe name or a replay record with that name in
    ``observed_recipe``. The record may also carry ``errors`` and
    ``wall_ms``. Raise on any physics failure. A negative, missing or
    ambiguous return leaves the current registry unchanged.
    """
    winner = decision.get("winner")
    baseline = decision.get("baseline")
    valid_baseline = baseline == "direct" or (winner == "compact" and baseline == "incident_reuse")
    if (not isinstance(scope, str) or len(scope) != 64 or any(c not in "0123456789abcdef" for c in scope)
            or decision.get("decision") != "promote" or not valid_baseline
            or winner not in _LAYERED_RECIPES or decision.get("runtime_scope") != scope):
        raise ValueError("provide an approved layered Jones decision for the actual scope")
    path = Path(path)
    with _locked(path):
        previous = json.loads(path.read_text()) if path.exists() else {
            "format": LAYERED_REGISTRY_FORMAT, "active": {}, "history": [],
        }
        if previous["format"] != LAYERED_REGISTRY_FORMAT or scope in previous["active"]:
            raise ValueError("layered registry format or incumbent has changed")
        pending = {"format": LAYERED_REGISTRY_FORMAT,
                   "active": previous["active"] | {scope: winner},
                   "history": previous["history"] + [{"scope": scope, "previous": previous["active"],
                                                      "decision": decision}]}
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            stage = Path(directory) / path.name
            _replace(stage, pending)
            receipt = verify(stage)
            if isinstance(receipt, dict):
                if receipt.keys() - {"observed_recipe", "errors", "wall_ms"}:
                    raise ValueError("ambiguous layered replay receipt")
                observed = receipt.get("observed_recipe")
                if "wall_ms" in receipt and not _finite_measurement(receipt["wall_ms"], positive=True):
                    raise ValueError("invalid layered replay duration")
                if "errors" in receipt and (
                    not isinstance(receipt["errors"], dict)
                    or any(not isinstance(key, str) or not _finite_measurement(value)
                           for key, value in receipt["errors"].items())
                ):
                    raise ValueError("invalid layered replay errors")
            else:
                observed = receipt
            if winner == "compact" and (
                not isinstance(receipt, dict) or not receipt.get("errors") or "wall_ms" not in receipt
            ):
                raise ValueError("compact layered replay needs numerical evidence and elapsed time")
            if not isinstance(observed, str) or observed != winner:
                raise ValueError("layered replay did not confirm the selected recipe")
            _replace(path, pending)
            return receipt


def restore_layered_recipe(path, scope):
    """Restore the exact active entries preceding the latest layered change."""
    path = Path(path)
    with _locked(path):
        record = json.loads(path.read_text())
        if (record["format"] != LAYERED_REGISTRY_FORMAT or not record["history"]
                or record["history"][-1]["scope"] != scope):
            raise ValueError("identify the most recent layered promotion to restore")
        entry = record["history"].pop()
        record["active"] = entry["previous"]
        _replace(path, record)
