"""Resource admission and provenance for the private Born profile."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys
from uuid import UUID

import numpy as np

from . import _born_policy as policy
from ._host_view import available as _available, host_row as _host_row
from .cuda_memory import cuda_allocation_failure

_THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
_SCHEDULERS = ("SLURM_JOB_ID", "PBS_JOBID", "LSB_JOBID", "JOB_ID", "KUBERNETES_SERVICE_HOST")


def _proc_bytes(path, field):
    line, = (line for line in Path(path).read_text().splitlines() if line.startswith(field + ":"))
    _, amount, units = line.split()
    policy.need(units == "kB" and int(amount) >= 0, "invalid " + field)
    return int(amount) * 1024


def host_remaining():
    """Return conservative live headroom, including the process address-space ceiling."""
    import resource

    policy.need(not any(os.environ.get(name) for name in _SCHEDULERS), "unmapped scheduler allocation")
    limit, _ = resource.getrlimit(resource.RLIMIT_AS)
    remaining = None
    if limit != resource.RLIM_INFINITY:
        remaining = max(0, limit - _proc_bytes("/proc/self/status", "VmSize"))
    return _available(remaining)


@lru_cache(maxsize=1)
def _read_profile(prefix, signature):
    from . import __file__, __version__

    return policy.read_private(prefix, Path(__file__).parent, __version__)


def _profile():
    if os.environ.get("NRSS_XRD_BORN_AUTO") == "0":
        _read_profile.cache_clear()
        return None, "disabled"
    if sys.platform != "linux" or sys.prefix == sys.base_prefix:
        return None, "inactive"
    try:
        stat = policy.private_path(sys.prefix).stat()
    except OSError:
        _read_profile.cache_clear()
        return None, "inactive"
    signature = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    record = _read_profile(sys.prefix, signature)
    return record, "unqualified" if record is not None else "invalid-profile"


def _device_baseline():
    """Use a physical, exclusively visible device with no reported compute residency."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    policy.need(visible.startswith("GPU-") and "," not in visible, "no physical CUDA assignment")
    args = ["nvidia-smi", "--id=" + visible, "--format=csv,noheader,nounits"]
    gpu = subprocess.check_output(
        args + ["--query-gpu=uuid,memory.free,memory.total,mig.mode.current"],
        text=True, timeout=3,
    ).strip()
    uuid, free, total, partition = (item.strip() for item in gpu.split(","))
    policy.need(uuid == visible and partition in ("Disabled", "[N/A]"),
                "unverified physical CUDA device")
    processes = subprocess.check_output(
        args + ["--query-compute-apps=pid,used_gpu_memory"], text=True, timeout=3,
    ).strip()
    policy.need(not processes and 0 < int(free) <= int(total), "no pre-context CUDA baseline")
    return uuid, int(free) * 2**20, int(total) * 2**20


@lru_cache(maxsize=4)
def _initial_device(pid, visible):
    # Save the initial free-space ceiling only. Live pressure is checked per call.
    try:
        policy.need(pid == os.getpid() and visible == os.getenv("CUDA_VISIBLE_DEVICES", ""),
                    "CUDA baseline identity changed")
        return _device_baseline()
    except _RESOURCE_ERRORS:
        return None


def prime_if_profiled():
    """Capture the assignment before importing CuPy or initializing the CUDA runtime."""
    profile, _ = _profile()
    if profile and any(entry["key"].startswith("cupy-") for entry in profile["entries"]):
        _initial_device(os.getpid(), os.getenv("CUDA_VISIBLE_DEVICES", ""))


_OBSERVER = ContextVar("born_cost_observer", default=None)


@contextmanager
def observe_cost():
    """Collect the genuine cost descriptors without authorizing a solver."""
    rows = []
    token = _OBSERVER.set(rows)
    try:
        yield rows
    finally:
        _OBSERVER.reset(token)


def _one_worker():
    policy.need(len(os.sched_getaffinity(0)) == 1 and all(os.getenv(k) == "1" for k in _THREADS),
                "unmeasured thread configuration")
    policy.need(not any(p.read_text().split() for p in Path("/proc/self/task").glob("*/children")),
                "unmeasured child workers")


@lru_cache(maxsize=1)
def _cpu():
    first = Path("/proc/cpuinfo").read_text().split("\n\n", 1)[0]
    fields = dict(tuple(part.strip() for part in line.split(":", 1)) for line in first.splitlines()
                  if ":" in line)
    return dict(model=fields["model name"], isa=sorted(fields["flags"].split()),
                blas=np.show_config(mode="dicts")["Build Dependencies"])


def _environment(backend, device=None):
    _one_worker()
    info = dict(backend=backend.name, array=backend.xp.__version__, numpy=np.__version__,
                python=list(sys.version_info[:3]), cpu=_cpu(), threads=dict.fromkeys(_THREADS, 1))
    if device is not None:
        runtime = backend.xp.cuda.runtime
        props = runtime.getDeviceProperties(backend.device)
        identity = "GPU-" + str(UUID(bytes=props["uuid"]))
        policy.need(identity == device[0], "CUDA allocation changed")
        info["device"] = dict(uuid=identity, model=props["name"].decode(),
                              capability=[props["major"], props["minor"]],
                              driver=runtime.driverGetVersion(), runtime=runtime.runtimeGetVersion())
    return policy.digest(info)


class BornDispatch:
    def __init__(self, backend, family, requested, incumbent):
        self.backend = backend
        self.key = f"{backend.name}-{family}"
        self.record = None
        self.observer = None
        self.initial = None
        self.device = None
        self.forecast = None
        self.provenance = dict(backend=backend.name, device=backend.device, requested=requested,
                               executed=incumbent, policy=policy.SCHEMA, source="incumbent",
                               reason="explicit-or-ineligible")
        if requested != "auto":
            self.provenance["source"] = "explicit"

    def _memory(self, extra):
        _one_worker()
        free = host_remaining()
        rss = _proc_bytes("/proc/self/smaps_rollup", "Rss")
        rows = dict(host=_host_row(initial=self.initial, free=free, current=rss, extra=extra))
        if self.device is not None:
            uuid, initial, total = self.device
            cuda = self.backend.xp.cuda
            with self.backend.context():
                device_free, runtime_total = cuda.runtime.memGetInfo()
                pool = self.backend.xp.get_default_memory_pool()
                live, reserved = pool.used_bytes(), pool.total_bytes()
                policy.need(0 <= device_free <= runtime_total <= total, "inconsistent CUDA capacity")
            # Total occupied memory is a conservative upper bound on this job's residency.
            # It already includes the pool, the context, and third-party allocations.
            rows["device"] = dict(initial=initial, free=device_free, current=total - device_free,
                                  extra=extra, live=live, reserved=reserved)
            self.provenance["device"] = uuid
        return rows

    def _require_memory(self, extra):
        rows = self._memory(extra)
        self.provenance["headroom_bytes"] = {
            key: policy.headroom(row, key == "device") for key, row in rows.items()
        }
        policy.fits(rows, self.device is not None)
        return rows

    def choose(self, plan, bucket, *, extra, incumbent_extra):
        if self.observer is not None:
            self.observer.append(dict(key=self.key, plan=plan, bucket=bucket,
                                      extra=int(extra), incumbent_extra=int(incumbent_extra)))
        if self.record is None:
            return None
        self.provenance.update(plan=policy.digest(plan), bucket=policy.digest(bucket))
        try:
            rows = self._require_memory(max(extra, incumbent_extra))
            selected, reason = policy.select(
                self.record, key=self.key, wheel=self.record["wheel"],
                environment=_environment(self.backend, self.device),
                plan=self.provenance["plan"], bucket=self.provenance["bucket"],
                eligible=True, memory=rows,
            )
            if selected is not None:
                self._require_memory(max(extra, incumbent_extra))
                self.forecast = incumbent_extra
                self.provenance["source"] = "private-profile"
            self.provenance["reason"] = reason
            return selected
        except _RESOURCE_ERRORS as exc:
            self.provenance["reason"] = "resource: " + str(exc)
            return None

    def retry(self, error):
        """Allow only a recognized allocation failure to use the checked incumbent."""
        if self.forecast is None:
            return False
        if not (cuda_allocation_failure(self.backend, error) or
                (self.device is None and isinstance(error, MemoryError))):
            return False
        return True

    def check_retry(self):
        # Run after exiting the exception handler so traceback-held buffers can be released.
        if self.device is not None:
            with self.backend.context():
                self.backend.synchronize()
                self.backend.xp.get_default_memory_pool().free_all_blocks()
        self._require_memory(self.forecast)
        self.provenance.update(source="incumbent", reason="allocation-fallback", retry=True)

    def observed(self, method):
        if self.provenance["source"] == "private-profile" and method != policy.ARM[self.key][1]:
            self.provenance.update(source="incumbent", reason="solver-fallback", retry=True)
        self.provenance["executed"] = method
        return self.provenance


_RESOURCE_ERRORS = (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.SubprocessError)


@contextmanager
def born_dispatch(backend, family, requested, incumbent, *, eligible):
    choice = BornDispatch(backend, family, requested, incumbent)
    if not eligible or requested != "auto" or choice.key not in policy.ARM:
        yield choice
        return
    choice.observer = _OBSERVER.get()
    record, reason = _profile()
    choice.provenance["reason"] = reason
    if not record or not any(entry["key"] == choice.key for entry in record["entries"]):
        yield choice
        return
    with _reserve(choice, record):
        yield choice


@contextmanager
def _reserve(choice, record):
    import fcntl

    # Both private backends of a build use one reservation. Other jobs are checked as pressure.
    fd = None
    try:
        fd = os.open(Path(sys.prefix).parent / ".born-admission.lock",
                     os.O_CREAT | os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _one_worker()
        choice.initial = host_remaining()
        policy.allowance(choice.initial)
        if choice.backend.name == "cupy":
            choice.device = _initial_device(os.getpid(), os.getenv("CUDA_VISIBLE_DEVICES", ""))
            policy.need(choice.device is not None, "no verified pre-context CUDA baseline")
        choice.record = record
    except _RESOURCE_ERRORS as exc:
        choice.provenance["reason"] = "resource: " + str(exc)
    try:
        yield
    finally:
        if fd is not None:
            os.close(fd)
