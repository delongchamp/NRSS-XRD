"""Bounded direct and reusable geometry contractions on NumPy or CuPy."""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np


def _dtypes(backend, precision):
    xp = backend.xp
    if precision == "double":
        return xp.float64, xp.complex128
    return xp.float32, xp.complex64


def _geometry(backend, positions_A, occupancy, displacement_A2, precision):
    real, _ = _dtypes(backend, precision)
    return tuple(backend.xp.asarray(array, dtype=real) for array in (positions_A, occupancy, displacement_A2))


@dataclass(frozen=True, slots=True, eq=False)
class ScalarGroups:
    """Prepared per-material indices and a representative site for each group."""

    representatives: object
    sites: tuple

    @classmethod
    def prepare(cls, xp, groups):
        return cls(xp.asarray([group[0] for group in groups]), tuple(xp.asarray(group) for group in groups))


@dataclass(frozen=True, slots=True, eq=False)
class DirectInputs:
    """Solver input arrays in the prepared backend and precision."""

    positions: object
    occupancy: object
    displacement: object
    q: object
    factors: object
    frame_factors: object
    f0_model: tuple | None
    scalar_groups: ScalarGroups | None

    @classmethod
    def prepare(cls, backend, precision, crystal, displacement, q, factors, frame_factors, f0_model, scalar_groups):
        xp = backend.xp
        real, complex_type = _dtypes(backend, precision)
        with backend.context():
            positions, occupancy, covariances = _geometry(backend, crystal.positions_A, crystal.occupancy, displacement, precision)
            q_device = None if q is None else xp.asarray(q, dtype=real)
            response = xp.asarray(factors, dtype=complex_type)
            frame_response = MappingProxyType({key: xp.asarray(value, dtype=complex_type) for key, value in frame_factors.items()})
            f0 = None if f0_model is None else tuple(xp.asarray(value, dtype=real) for value in f0_model)
            groups = None if scalar_groups is None else ScalarGroups.prepare(xp, scalar_groups)
            backend.synchronize()
        return cls(positions, occupancy, covariances, q_device, response, frame_response, f0, groups)


def _phase_rows(xp, q, positions, weights, covariance):
    attenuation = xp.einsum("qi,aij,qj->qa", q, covariance, q)
    return xp.exp(-0.5 * attenuation - 1j * (q @ positions.T)) * weights


def build_phase_cache(backend, positions_A, occupancy, displacement_A2, q_xyz, precision, workspace_bytes):
    """Precompute phase and occupancy rows when they fit the workspace budget."""
    real, complex_type = _dtypes(backend, precision)
    estimate = len(q_xyz) * len(positions_A) * (4 * np.dtype(real).itemsize + 2 * np.dtype(complex_type).itemsize)
    if estimate > workspace_bytes:
        return None
    xp = backend.xp
    with backend.context():
        phase = _phase_rows(
            xp, xp.asarray(q_xyz, dtype=real),
            *_geometry(backend, positions_A, occupancy, displacement_A2, precision),
        )
        backend.synchronize()
    if backend.device is None:
        phase.setflags(write=False)
    return phase


def direct_amplitudes(
    backend, positions_A, occupancy, displacement_A2, q_xyz, factors, precision, workspace_bytes,
    f0_model=None, *, phase_cache=None, scalar_groups=None, contraction="einsum",
):
    """Sum independent signed site responses over bounded q blocks."""
    xp = backend.xp
    real, complex_type = _dtypes(backend, precision)
    geometry = None if phase_cache is not None else _geometry(
        backend, positions_A, occupancy, displacement_A2, precision,
    )
    responses = xp.asarray(factors, dtype=complex_type)
    if f0_model is not None:
        coefficients, offsets = (xp.asarray(value, dtype=real) for value in f0_model)
        channel_identity = xp.ones(1, dtype=real) if responses.ndim == 2 else xp.eye(3, dtype=real).ravel()
    n_scan, n_sites = responses.shape[:2]
    channels = int(np.prod(responses.shape[2:]))
    flat = responses.reshape(n_scan, n_sites, channels)
    if scalar_groups is not None:
        if not isinstance(scalar_groups, ScalarGroups):
            scalar_groups = ScalarGroups.prepare(xp, scalar_groups)
        flat = flat[:, scalar_groups.representatives, :]
    output = xp.empty((n_scan, len(q_xyz), channels), dtype=complex_type)
    real_bytes = np.dtype(real).itemsize
    row_bytes = n_sites * (4 * real_bytes + 2 * responses.dtype.itemsize)
    row_bytes += n_scan * channels * responses.dtype.itemsize
    if f0_model is not None:
        row_bytes += n_sites * 9 * real_bytes
    block_size = workspace_bytes // row_bytes
    if not block_size:
        raise ValueError(f"backend_options.workspace_bytes needs at least {row_bytes} bytes for one q row")
    for start in range(0, len(q_xyz), block_size):
        block = slice(start, min(len(q_xyz), start + block_size))
        q = xp.asarray(q_xyz[block], dtype=real) if phase_cache is None or f0_model is not None else None
        phase = _phase_rows(xp, q, *geometry) if phase_cache is None else phase_cache[block]
        if scalar_groups is None:
            coefficients_by_q = phase
        else:
            coefficients_by_q = xp.stack([phase[:, group].sum(axis=1) for group in scalar_groups.sites], axis=1)
        if contraction == "einsum":
            summed = xp.einsum("qa,eac->eqc", coefficients_by_q, flat)
        elif contraction == "matmul":
            summed = coefficients_by_q @ flat
        else:
            raise ValueError("unknown direct contraction")
        if f0_model is not None:
            s2 = xp.sum(q**2, axis=1) / (4 * xp.pi)**2
            scale = xp.exp(-s2[:, None, None] * coefficients[None, :, 4:8])
            f0 = xp.sum(scale * coefficients[None, :, :4], axis=2) + offsets
            correction = xp.sum(phase * f0, axis=1)
            summed += correction[None, :, None] * channel_identity[None, None, :]
        output[:, block] = summed
    return output.reshape((n_scan, len(q_xyz)) + responses.shape[2:])
