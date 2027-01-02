"""Versioned work estimates for continuous Born powder methods."""

from functools import lru_cache
from hashlib import sha256
import json
from math import ceil, isfinite, log2
import os
from pathlib import Path

from .qualified_recipes import _canonical, _hash, _publish

METHODS = ("direct", "fourier_bessel", "split_fft")
FEATURES = ("tiles", "site_phase", "projection", "lattice", "fft", "recurrence")
_SCHEMA = "cp2d-dispatch-1"

# Work features are normalized to one million operations. Coefficients are
# time estimates in milliseconds, for each device type and execution method.
# They predict ordering. The live byte planner decides whether a tile fits.
_PORTABLE = {
    "numpy": {
        "direct": (2.4566, 44.6816, 0., 0., 0., 0.),
        "fourier_bessel": (8.767, 0., 153.3829, 0., 5.6952, 51.0665),
        "split_fft": (3.6593, 35.2833, 0., 0., 21.7238, 0.),
    },
    "cupy": {
        "direct": (8.8061, 0.4403, 0., 0., 0., 0.),
        "fourier_bessel": (49.1728, 0., 0., 0., 12.2432, 0.),
        "split_fft": (11.7941, 0., 0., 1.5568, 0., 0.),
    },
}


def work_features(method, support, rays, sites, groups, channels, repeats, tile, *, reused=False):
    """Estimate complete two-rule work for one pole and scan."""
    columns = [float(ceil(rays / tile)), 0., 0., 0., 0., 0.]
    if method == "direct":
        nodes = sum(support.widths(method, step) for step in (0, 1))
        columns[1] = nodes * sites
        columns[2] = nodes * groups * channels
        columns[3] = nodes * sum(n > 1 for n in repeats)
    elif method == "split_fft":
        for step in (0, 1):
            p, w, _ = support.widths(method, step)
            if not reused:
                columns[1] += p * sites
                columns[2] += p * groups * channels
                columns[4] += p * log2(p) * channels
            columns[3] += w * sum(n > 1 for n in repeats)
            columns[4] += w * log2(w)
    elif method == "fourier_bessel":
        for step in (0, 1):
            n, cell, axes = support.widths(method, step)
            columns[2] += (2 * cell + 1) * groups * channels
            columns[4] += n * log2(n) * (channels + sum(r > 1 for r in repeats))
            columns[5] += sites * (cell + 1) + sum(r * (m + 1) for r, m in zip(repeats, axes, strict=True))
    else:
        raise ValueError(f"unknown continuous spin method {method!r}")
    return (columns[0], *(number * rays / 1e6 for number in columns[1:]))


@lru_cache(maxsize=1)
def source_identity():
    """Bind a profile to the installed continuous spin implementation."""
    root = Path(__file__).resolve().parent
    files = ("_powder_bessel.py", "_powder_spin.py", "_powder_runtime.py", "_powder_policy.py",
             "_born_resources.py", "diffraction.py", "domains.py", "panel_solve.py", "powder.py")
    digest = sha256()
    for name in files:
        digest.update(name.encode())
        digest.update(sha256((root / name).read_bytes()).digest())
    return digest.hexdigest()


def _runtime_signature(backend):
    if backend.name == "numpy":
        import platform

        cpu = platform.processor() or platform.machine()
        try:
            with Path("/proc/cpuinfo").open() as handle:
                cpu = next((line.partition(":")[2].strip() for line in handle if line.startswith("model name")), cpu)
        except OSError:
            pass
        import scipy

        return dict(name=backend.name, library=backend.xp.__version__, scipy=scipy.__version__, cpu=cpu,
                    threads={k: os.getenv(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    xp = backend.xp
    with backend.context():
        hardware = xp.cuda.runtime.getDeviceProperties(backend.device)
        return dict(name=backend.name, library=xp.__version__, runtime=xp.cuda.runtime.runtimeGetVersion(),
                    driver=xp.cuda.runtime.driverGetVersion(), model=hardware["name"].decode(),
                    capability=[hardware["major"], hardware["minor"]])


def profile_record(backend, coefficients, evidence_sha256):
    """Construct a candidate profile from a measured and independently audited race."""
    payload = dict(schema=_SCHEMA, source_sha256=source_identity(), backend=_runtime_signature(backend),
                   evidence_sha256=evidence_sha256, coefficients={name: list(rates) for name, rates in coefficients.items()})
    return dict(payload=payload, sha256=_hash(_canonical(payload)))


def _validated(record, backend):
    if set(record) != {"payload", "sha256"} or _hash(_canonical(record["payload"])) != record["sha256"]:
        raise ValueError("continuous spin profile checksum mismatch")
    payload = record["payload"]
    if (payload["schema"] != _SCHEMA or payload["source_sha256"] != source_identity()
            or payload["backend"] != _runtime_signature(backend)):
        raise ValueError("continuous spin profile build or runtime mismatch")
    evidence = payload["evidence_sha256"]
    if not isinstance(evidence, str) or len(evidence) != 64 or any(x not in "0123456789abcdef" for x in evidence):
        raise ValueError("continuous spin profile evidence digest")
    coefficients = payload["coefficients"]
    if set(coefficients) != set(METHODS):
        raise ValueError("continuous spin profile method list")
    for rates in coefficients.values():
        if (len(rates) != len(FEATURES) or not all(type(r) in (float, int) and isfinite(r) and 0 <= r <= 1e6 for r in rates)
                or not any(rates)):
            raise ValueError("continuous spin profile work coefficients")
    return coefficients


def selected_coefficients(backend):
    """Use portable rates or an explicitly selected installation-bound profile."""
    path = os.getenv("NRSS_XRD_POWDER_PROFILE")
    portable = _PORTABLE[backend.name]
    if path is None:
        return portable, "portable"
    try:
        file = Path(path)
        if file.stat().st_size > 65536:
            raise ValueError("oversize continuous spin profile")
        return _validated(json.loads(file.read_text()), backend), "validated-profile"
    except (OSError, TypeError, KeyError, ValueError):
        return portable, "stale-or-invalid-profile"


def activate_profile(path, record, backend, verify):
    """Publish verified rates atomically and restore prior bytes on failed readback."""
    path = Path(path)
    rates = _validated(record, backend)
    if not verify(rates):
        raise ValueError("continuous spin profile failed staged verification")
    original = path.read_bytes() if path.exists() else None
    _publish(path, _canonical(record))
    try:
        if _validated(json.loads(path.read_text()), backend) != rates or not verify(rates):
            raise ValueError("continuous spin profile failed published verification")
    except BaseException:
        _publish(path, original)
        raise
