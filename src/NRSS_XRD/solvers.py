"""Direct signed structure factors shared by the NumPy and CuPy adapters."""

import numpy as np


def direct_amplitudes(backend, positions_A, occupancy, displacement_A2, q_xyz, factors, precision, workspace_bytes):
    """Sum independent site responses over bounded q blocks."""
    xp = backend.xp
    real = xp.float64 if precision == "double" else xp.float32
    complex_type = xp.complex128 if precision == "double" else xp.complex64
    positions = xp.asarray(positions_A, dtype=real)
    covariance = xp.asarray(displacement_A2, dtype=real)
    weights = xp.asarray(occupancy, dtype=real)
    responses = xp.asarray(factors, dtype=complex_type)
    n_scan, n_sites = responses.shape[:2]
    channels = int(np.prod(responses.shape[2:]))
    flat = responses.reshape(n_scan, n_sites, channels)
    output = xp.empty((n_scan, len(q_xyz), channels), dtype=complex_type)
    row_bytes = n_sites * (4 * positions.dtype.itemsize + 2 * responses.dtype.itemsize)
    row_bytes += n_scan * channels * responses.dtype.itemsize
    block_size = workspace_bytes // row_bytes
    if not block_size:
        raise ValueError(f"backend_options.workspace_bytes needs at least {row_bytes} bytes for one q row")
    for start in range(0, len(q_xyz), block_size):
        block = slice(start, min(len(q_xyz), start + block_size))
        q = xp.asarray(q_xyz[block], dtype=real)
        attenuation = xp.einsum("qi,aij,qj->qa", q, covariance, q)
        phase = xp.exp(-0.5 * attenuation - 1j * (q @ positions.T)) * weights
        output[:, block] = xp.einsum("qa,eac->eqc", phase, flat)
    return output.reshape((n_scan, len(q_xyz)) + responses.shape[2:])
