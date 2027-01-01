"""CUDA budget instrumentation from device counters and reconciled CUPTI traces."""

from ctypes import CDLL, POINTER, Structure, byref, c_char_p, c_uint, c_uint64, c_void_p, sizeof
import subprocess


class MemoryInfo(Structure):
    _fields_ = [("version", c_uint), ("total", c_uint64), ("reserved", c_uint64),
                ("free", c_uint64), ("used", c_uint64)]


def device_memory(uuid):
    """Read device memory without creating a CUDA context."""
    nvml = CDLL("libnvidia-ml.so.1")
    nvml.nvmlDeviceGetHandleByUUID.argtypes = (c_char_p, POINTER(c_void_p))
    nvml.nvmlDeviceGetMemoryInfo_v2.argtypes = (c_void_p, POINTER(MemoryInfo))

    def check(result):
        if result:
            raise RuntimeError(f"NVML device memory query failed with status {result}")

    check(nvml.nvmlInit_v2())
    try:
        handle = c_void_p()
        check(nvml.nvmlDeviceGetHandleByUUID(uuid.encode(), byref(handle)))
        info = MemoryInfo()
        info.version = sizeof(info) | (2 << 24)
        check(nvml.nvmlDeviceGetMemoryInfo_v2(handle, byref(info)))
        return {name: int(getattr(info,name)) for name in ("total","reserved","free","used")}
    finally:
        check(nvml.nvmlShutdown())


def make_budget(uuid, budget_bytes=None, *, version=1):
    counters = device_memory(uuid)
    free = counters["free"]
    budget = 4*free//5 if budget_bytes is None else budget_bytes
    if type(budget) is not int or not 0 < budget <= free:
        raise ValueError("CUDA memory budget must be positive and at most initially free device memory")
    result = dict(format=f"cuda-initial-free-v{version}", device_uuid=uuid, initially_free_bytes=free,
                  initially_allocated_bytes=counters["used"], driver_reserved_bytes=counters["reserved"],
                  device_total_bytes=counters["total"], budget_bytes=budget, default_budget=budget_bytes is None)
    if version == 2:
        addresses = subprocess.check_output(
            ["nvidia-smi", "--id", uuid, "--query-gpu=pci.bus_id", "--format=csv,noheader"], text=True,
        ).splitlines()
        address, = addresses
        domain, bus, device = address.split(":")
        result["pci_bus_id"] = f"{int(domain, 16):04x}:{bus.lower()}:{device.lower()}"
    elif version != 1:
        raise ValueError("unknown CUDA budget version")
    return result


def compute_residency(uuid):
    """Record the CUDA processes and their resident MiB on the measured device."""
    response = subprocess.check_output(
        ["nvidia-smi", "--id", uuid, "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        text=True,
    )
    return {pid: int(resident) for pid, resident in (line.split(", ") for line in response.splitlines())}


def trace_charge(trace, initial, final):
    """Charge the full context and peak VRAM growth once against initial free memory."""
    total = trace.get("measured_absolute_cuda_total_bytes")
    method = "pool-allocation-snapshots"
    if total is None and trace["trace_complete_at_markers"]:
        total = trace.get("absolute_cuda_total_bytes")
        method = "reconciled-lifetimes"
    baseline = trace["measurements"]["baseline"]["device_used_bytes"]
    completed = trace["measurements"]["completed"]["device_used_bytes"]
    dispatch = trace["measurements"].get("dispatch", {"device_used_bytes": baseline})["device_used_bytes"]
    events = trace["device_lifetimes_after_baseline"]
    snapshots = [baseline, *(row["device_used_bytes"] for row in trace["device_usage_after_pool_allocations"]), completed]
    if (total is None and events and all(event[0] == 1 for event in events)
            and not trace["invalid_or_dropped"] and not trace["pool_hook_errors"]
            and trace["async_event_count"] == trace["async_pool_reserved_high_bytes"] == 0
            and trace["device_bytes_at_end"] == trace["known_device_peak_bytes"]
            and completed == trace["observed_device_peak_bytes"]
            and all(first <= second for first,second in zip(snapshots,snapshots[1:]))):
        # CUDA's fully resident driver pages can exceed the individual payload
        # sizes in the activity stream. With no device releases, the final
        # synchronized device count includes all preceding growth.
        total, method = completed, "retained-device-growth"
    if total is None:
        raise ValueError("CUDA lifetime trace could not certify an absolute peak")
    if initial["total"] != final["total"] or initial["reserved"] != final["reserved"]:
        raise ValueError("CUDA device capacity changed during peak measurement")
    # CUDA memory counters omit driver-reserved bytes. Account for existing
    # residency only once, and bound disagreement by the two counter frames.
    if min(baseline, completed) < initial["used"] or final["used"] < initial["used"]:
        raise ValueError("Pre-existing CUDA usage changed during peak measurement")
    if abs(final["used"] - completed) > 2**20:
        raise ValueError("CUDA and NVML do not agree at completion")
    charged = total - initial["used"]
    return dict(cuda_total=charged, accounting=dict(initial=initial, final=final,
                execution_baseline_bytes=dispatch, cold_trace_baseline_bytes=baseline, completed_device_used_bytes=completed,
                device_peak_bytes=total, preexisting_subtracted_bytes=initial["used"],
                measured_peak_increment_bytes=max(0,total-dispatch),measurement_method=method,
                lifetime_allocations=sum(event[0] == 1 for event in events),
                lifetime_releases=sum(event[0] == 2 for event in events),physical_samples=len(snapshots)))
