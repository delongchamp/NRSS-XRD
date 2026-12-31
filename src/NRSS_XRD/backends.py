"""Backend discovery and scoped NumPy or CUDA runtime operations."""

from contextlib import nullcontext
from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec
from types import ModuleType
from typing import Protocol

import numpy as np


class Backend(Protocol):
    """Array operations used by direct solvers."""

    xp: ModuleType
    name: str
    device: int | None

    def context(self): ...
    def to_host(self, array): ...
    def synchronize(self): ...


@dataclass(frozen=True, slots=True)
class _ArrayBackend:
    xp: ModuleType
    name: str
    device: int | None = None

    def context(self):
        return nullcontext() if self.device is None else self.xp.cuda.Device(self.device)

    def to_host(self, array):
        return np.asarray(array) if self.device is None else self.xp.asnumpy(array)

    def synchronize(self):
        if self.device is not None:
            self.xp.cuda.get_current_stream().synchronize()


def known_backends():
    """Return the supported array backends."""
    return ("numpy", "cupy")


def resolve_backend(name, device=None) -> Backend:
    """Resolve an explicit backend or raise with its runtime requirements."""
    if name == "numpy":
        if device is not None:
            raise ValueError("backend_options.device applies only to cupy")
        return _ArrayBackend(np, "numpy")
    if name != "cupy":
        raise ValueError(f"backend must be one of {known_backends()}, got {name!r}")
    from ._born_dispatch import prime_if_profiled

    prime_if_profiled()
    try:
        cupy = import_module("cupy")
        count = cupy.cuda.runtime.getDeviceCount()
    except Exception as exc:
        raise RuntimeError(
            "backend='cupy' requires a visible CUDA device and compatible CuPy wheel "
            "(install NRSS-XRD[gpu] for CUDA 13)"
        ) from exc
    ordinal = 0 if device is None else device
    if not 0 <= ordinal < count:
        raise RuntimeError(f"backend='cupy' requested device {ordinal}, found {count} visible CUDA devices")
    return _ArrayBackend(cupy, "cupy", ordinal)


def available_backends():
    """Return backends usable in the current process, probing an installed CuPy."""
    try:
        installed = find_spec("cupy") is not None
    except ValueError:
        installed = False
    if installed:
        try:
            resolve_backend("cupy")
        except RuntimeError:
            pass
        else:
            return known_backends()
    return ("numpy",)


def get_backend_info(name="numpy", *, device=None):
    """Return resolved backend, array library version and device when applicable."""
    backend = resolve_backend(name, device)
    info = {"backend": backend.name, "version": backend.xp.__version__, "device": backend.device}
    if backend.device is not None:
        runtime = backend.xp.cuda.runtime
        props = runtime.getDeviceProperties(backend.device)
        info["device_name"] = props["name"].decode()
        uuid = props.get("uuid")
        if isinstance(uuid, bytes):
            info["device_uuid"] = uuid.hex()
        info["runtime"] = runtime.runtimeGetVersion()
        info["driver"] = runtime.driverGetVersion()
    return info
