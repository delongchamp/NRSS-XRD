"""Live headroom for Born planning without private calibration requirements."""
from dataclasses import dataclass
import os
from pathlib import Path
import sys

from ._host_view import budget_bytes, snapshot


@dataclass(frozen=True, slots=True)
class Headroom:
    host: int
    device: int
    host_source: str
    device_source: str | None
    rss_bytes: int | None
    device_free: int | None
    pool_live: int | None
    pool_reserved: int | None


def _positive_env(name):
    value = os.getenv(name)
    if value is None:
        return None
    if not value.isascii() or not value.isdecimal() or len(value) > 18 or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _proc_status(field):
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(field + ":"):
            _, value, units = line.split()
            if units == "kB":
                return int(value)*1024
    raise ValueError(f"missing process {field}")


def _host():
    cap = budget_bytes()
    try:
        import resource
    except ImportError:
        resource = None
    if sys.platform == "linux" and Path("/proc/meminfo").is_file():
        rss = _proc_status("VmRSS")
        address = None
        if resource is not None:
            limit, _ = resource.getrlimit(resource.RLIMIT_AS)
            if limit != resource.RLIM_INFINITY:
                address = max(0, limit-_proc_status("VmSize"))
        view = snapshot(address, portable=True)
        scheduler = _positive_env("SLURM_MEM_PER_NODE")
        if scheduler is None:
            per_cpu = _positive_env("SLURM_MEM_PER_CPU")
            if per_cpu is not None:
                scheduler = per_cpu*(_positive_env("SLURM_CPUS_PER_TASK") or 1)
        if scheduler is not None:
            allocation = scheduler << 20
            cap = min(cap, allocation) if cap is not None else allocation
        known_job = any(os.getenv(key) for key in ("SLURM_JOB_ID", "PBS_JOBID", "LSB_JOBID"))
        if known_job and cap is None and not view["controller_remainders"]:
            raise ValueError("unmapped scheduler memory allocation; set NRSS_XRD_HOST_BUDGET_MIB")
        return view["available"], rss, cap, "linux-"+view["controller"]
    if resource is not None:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss *= 1 if sys.platform == "darwin" else 1024
        limit, _ = resource.getrlimit(resource.RLIMIT_AS)
        if limit != resource.RLIM_INFINITY:
            raise ValueError("finite address-space limit without live usage telemetry")
    else:
        rss = None
    try:
        available = os.sysconf("SC_AVPHYS_PAGES")*os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        available = None
    if cap is not None and rss is None:
        raise ValueError("cannot measure RSS for NRSS_XRD_HOST_BUDGET_MIB")
    # Unknown portable headroom gets a small, finite incremental allowance.
    if not available or available < 0:
        available = (80 << 20) + (rss or 0)
        source = "bounded-unknown"
    else:
        source = "os-available"
    return available, rss, cap, source


class BornResources:
    def __init__(self, medium):
        self.medium = medium
        self.initial_host, _, self.host_cap, _ = _host()
        self.initial_device = None
        self.device_cap = None
        if medium.name == "cupy":
            self.initial_device = _positive_env("NRSS_XRD_CUDA_INITIAL_FREE_BYTES")
            cap = _positive_env("NRSS_XRD_CUDA_BUDGET_MIB")
            self.device_cap = None if cap is None else cap << 20
            if self.initial_device is not None:
                from uuid import UUID
                props = medium.xp.cuda.runtime.getDeviceProperties(medium.device)
                actual = "GPU-"+str(UUID(bytes=props["uuid"]))
                if os.getenv("CUDA_VISIBLE_DEVICES") != actual:
                    raise ValueError("initial CUDA memory baseline needs the assigned GPU UUID")

    def read(self):
        live_host, rss, cap, host_source = _host()
        host_ceiling = 4*self.initial_host//5
        for bound in (self.host_cap, cap):
            if bound is not None:
                host_ceiling = min(host_ceiling, bound)
        host = max(0, min(host_ceiling-(rss or 0), 4*live_host//5))
        if self.medium.name != "cupy":
            return Headroom(host, 0, host_source, None, rss, None, None, None)

        xp = self.medium.xp
        with self.medium.context():
            free, total = xp.cuda.runtime.memGetInfo()
            pool = xp.get_default_memory_pool()
            live, reserved = pool.used_bytes(), pool.total_bytes()
            active_pool = getattr(xp.cuda.get_allocator(), "__self__", None)
            limit = active_pool.get_limit() if hasattr(active_pool, "get_limit") else 0
            allocated = active_pool.total_bytes() if limit else 0
        if not 0 <= live <= reserved <= total or not 0 <= free <= total:
            raise ValueError("inconsistent CUDA memory telemetry")
        initial = self.initial_device
        if initial is None:
            # Free is observed after CUDA initialization, with all existing
            # context, pool and non-pool residency already removed.
            device = 4*free//5
            source = "live-context"
        else:
            if initial > total:
                raise ValueError("initial CUDA free memory exceeds device capacity")
            # Residency since the baseline includes context and retained blocks.
            # Do not subtract the pool again or count it as reusable.
            budget = 4*initial//5 if self.device_cap is None else min(self.device_cap, initial)
            device = min(free, budget-max(0, initial-free))
            source = "assigned-pre-context"
        if self.device_cap is not None and initial is None:
            device = min(device, self.device_cap)
        if limit:
            device = min(device, max(0, limit-allocated))
        return Headroom(host, max(0, device), host_source, source, rss, free, live, reserved)


def allocation_failure(medium, error):
    """Recognize accelerator, host staging and standard host allocation failures."""
    from .cuda_memory import cuda_allocation_failure
    return isinstance(error, MemoryError) or cuda_allocation_failure(medium, error)
