"""Versioned physical CUDA budget and runtime admission checks."""

import re
from uuid import UUID


_DEVICE_FORMATS = ("cuda-initial-free-v1", "cuda-initial-free-v2")
_BATCH_FIELDS = {"ray_block", "trial_workspace_bytes"}
_FAMILY_TUNING = {family: set() for family in (
    "B", "M", "R", "E", "S", "H", "P172", "P075", "T", "O1", "O2", "O3", "ET",
    "ANGLE", "SPARSE", "JOINT", "CBOX", "CGAU", "CEXP", "CDWB", "CEDIT", "CMIX",
)}
_FAMILY_TUNING.update(I=_BATCH_FIELDS, W=_BATCH_FIELDS)
_FAMILY_TUNING.update({name: {"trial_workspace_bytes"} for name in ("CBOX","CGAU","CEXP","CDWB","CEDIT","CMIX")})
_FAMILY_TUNING.update({name: {"trial_workspace_bytes","pole_block"} for name in ("ANGLE","SPARSE","JOINT")})


def validate_cuda_budget(contract):
    """Return the frozen budget after checking the initial device accounting."""
    version = contract["format"]
    if version not in _DEVICE_FORMATS:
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
    if version == _DEVICE_FORMATS[1] and not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]",
                                                          contract["pci_bus_id"]):
        raise ValueError("CUDA budget needs the physical device PCI address")
    return budget


def validate_cuda_tuning(family, tuning, limit):
    """Allow only parameters consumed by this family with physical bounds."""
    if family not in _FAMILY_TUNING or not isinstance(tuning, dict) or not tuning.keys() <= _FAMILY_TUNING[family]:
        raise ValueError("unexpected CUDA tuning for this workflow")
    ceiling = dict(ray_block=min(2**31 - 1, limit//24), trial_workspace_bytes=limit, pole_block=min(2**31-1,limit//16))
    if any(type(value) is not int or not 0 < value <= ceiling[key] for key, value in tuning.items()):
        raise ValueError("CUDA tuning exceeds the frozen resource bounds")


def validate_cuda_envelope(envelope):
    """Check the cold peak, incremental demand and versioned tuning schema."""
    limit = validate_cuda_budget(envelope["budget"])
    peak, available = envelope["peak_bytes"], envelope["required_free_bytes"]
    tuning = envelope["tuning"]
    if (type(peak) is not int or not 0 < peak <= limit or type(available) is not int or not 0 < available <= peak):
        raise ValueError("invalid CUDA memory envelope")
    if envelope["budget"]["format"] == _DEVICE_FORMATS[0]:
        if (set(tuning) != _BATCH_FIELDS or any(type(value) is not int or value < 1 for value in tuning.values())
                or tuning["trial_workspace_bytes"] > limit):
            raise ValueError("invalid legacy CUDA pixel tuning")
    else:
        validate_cuda_tuning(envelope["family"], tuning, limit)


def cuda_budget_eligible(envelope, medium, *, family=None, ceilings=None):
    """Require the certified device and enough currently free incremental VRAM."""
    validate_cuda_envelope(envelope)
    if medium is None or medium.name != "cupy":
        return False
    budget = envelope["budget"]
    v2 = budget["format"] == _DEVICE_FORMATS[1]
    if v2 and envelope["family"] != family:
        return False
    if not v2 and family not in (None, "I"):
        return False
    if ceilings is not None and any(
            value > ceilings[key] for key, value in envelope["tuning"].items() if key in ceilings):
        return False
    runtime = medium.xp.cuda.runtime
    try:
        with medium.context():
            identity = runtime.getDeviceProperties(medium.device)["uuid"]
            uuid = "GPU-"+str(UUID(bytes=identity))
            if uuid != budget["device_uuid"]:
                return False
            if v2 and medium.xp.cuda.Device(medium.device).pci_bus_id.lower() != budget["pci_bus_id"]:
                return False
            available, total = runtime.memGetInfo()
            if v2 and total + budget["driver_reserved_bytes"] != budget["device_total_bytes"]:
                return False
    except (runtime.CUDARuntimeError, OSError, KeyError, TypeError, ValueError):
        return False
    return available >= envelope["required_free_bytes"]


def cuda_allocation_failure(medium, error):
    """Identify only CUDA memory exhaustion for a measured fallback."""
    if medium.name != "cupy":
        return False
    cuda = medium.xp.cuda
    return isinstance(error,cuda.memory.OutOfMemoryError) or (
        isinstance(error,cuda.runtime.CUDARuntimeError) and error.status == 2
    )


def working_space(medium, explicit_bytes, *, budget=None, resident_bytes=0):
    """Estimate temporary workspace before allocation with a user-controlled ceiling.

    Physical free memory already excludes all residency at lookup. The declared
    resident cache is subtracted from the local workspace ceiling separately.
    """
    if medium.name != "cupy":
        return max(0, explicit_bytes-resident_bytes), "user ceiling"
    with medium.context():
        free, _ = medium.xp.cuda.runtime.memGetInfo()
    ceiling = max(0, explicit_bytes-resident_bytes)
    if budget is None:
        limit = 65*free//100-resident_bytes
        return max(0, min(ceiling, limit)), "compatibility estimate" if limit < ceiling else "user ceiling"
    contract = validate_cuda_budget(budget)
    growth = max(0, budget["initially_free_bytes"]-free)
    cushion = min(64*2**20, contract//32)
    remaining = max(0, min(free, contract-growth)-cushion)
    return min(ceiling, remaining), "remaining device budget" if remaining < ceiling else "user ceiling"
