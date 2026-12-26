"""Versioned physical CUDA budget and runtime admission checks."""

from uuid import UUID


def validate_cuda_budget(contract):
    """Return the frozen budget after checking the initial device accounting."""
    if contract["format"] != "cuda-initial-free-v1":
        raise ValueError("unknown CUDA memory policy")
    uuid = contract["device_uuid"]
    if not uuid.startswith("GPU-") or uuid != "GPU-"+str(UUID(uuid[4:])):
        raise ValueError("CUDA budget needs a physical device UUID")
    values = [contract[k] for k in ("initially_free_bytes","initially_allocated_bytes",
                                   "driver_reserved_bytes","device_total_bytes","budget_bytes")]
    if any(type(value) is not int or value < 0 for value in values):
        raise ValueError("CUDA budget requires a device memory snapshot in bytes")
    free, occupied, reserved, total, budget = values
    automatic = contract["default_budget"]
    if (not 0 < budget <= free or free+occupied+reserved != total or type(automatic) is not bool
            or (automatic and budget != 4*free//5)):
        raise ValueError("inconsistent initial CUDA memory accounting")
    return budget


def validate_cuda_envelope(envelope):
    """Check the measured envelope and the only accepted pixel tuning fields."""
    limit = validate_cuda_budget(envelope["budget"])
    peak, available = envelope["peak_bytes"], envelope["required_free_bytes"]
    tuning = envelope["tuning"]
    if (type(peak) is not int or not 0 < peak <= limit
            or type(available) is not int or not 0 < available <= peak
            or set(tuning) != {"ray_block","trial_workspace_bytes"}
            or any(type(value) is not int or value < 1 for value in tuning.values())
            or tuning["trial_workspace_bytes"] > limit):
        raise ValueError("invalid CUDA memory envelope")


def cuda_budget_eligible(envelope, medium):
    """Require the certified device and enough currently free incremental VRAM."""
    validate_cuda_envelope(envelope)
    if medium is None or medium.name != "cupy":
        return False
    runtime = medium.xp.cuda.runtime
    try:
        with medium.context():
            identity = runtime.getDeviceProperties(medium.device)["uuid"]
            uuid = "GPU-"+str(UUID(bytes=identity))
            if uuid != envelope["budget"]["device_uuid"]:
                return False
            available, _ = runtime.memGetInfo()
    except runtime.CUDARuntimeError:
        return False
    return available >= envelope["required_free_bytes"]


def cuda_allocation_failure(medium, error):
    """Identify only CUDA memory exhaustion for a measured fallback."""
    cuda = medium.xp.cuda
    return isinstance(error,cuda.memory.OutOfMemoryError) or (
        isinstance(error,cuda.runtime.CUDARuntimeError) and error.status == 2
    )
