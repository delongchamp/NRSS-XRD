"""Transverse Jones bases, beam coherencies and outgoing analyzers."""

import numpy as np

from .conventions import frozen, real_array, unit_vector


def transverse_frame(k_in, direction):
    """Return in-plane tangent and s = k_in × tangent for the declared plane."""
    k_in = unit_vector(k_in, "k_in")
    reference = unit_vector(direction, "plane_direction")
    projected = reference - (reference @ k_in) * k_in
    if np.linalg.norm(projected) < 1e-12:
        raise ValueError("plane_direction must define a plane with k_in")
    tangent = projected / np.linalg.norm(projected)
    return tangent, np.cross(k_in, tangent)


def analyzer_vectors(k_out, s):
    """Return rows (s, p) with p = s × k_out for a fixed scattering plane."""
    s = np.broadcast_to(s, k_out.shape)
    return np.stack([s, np.cross(s, k_out)], axis=-2)


def polarization_vectors(k_in, fields):
    """Validate and normalize Cartesian complex fields with one incident axis."""
    vectors = np.atleast_2d(fields)
    if (
        vectors.ndim != 2 or vectors.shape[1] != 3 or not len(vectors)
        or vectors.dtype.kind not in "fiuc" or not np.all(np.isfinite(vectors))
    ):
        raise ValueError("polarization must contain one or more finite Cartesian Jones vectors")
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms <= 0) or np.any(~np.isfinite(norms)) or np.any(abs(vectors @ k_in) > 1e-12 * norms):
        raise ValueError("polarization vectors must be nonzero and transverse to k_in")
    return frozen(vectors.astype(np.complex128) / norms[:, None])


def coherency_matrices(k_in, values):
    """Validate positive semidefinite transverse Cartesian density matrices."""
    matrices = np.asarray(values)
    if matrices.shape == (3, 3):
        matrices = matrices[None]
    if (
        matrices.ndim != 3 or matrices.shape[1:] != (3, 3) or not len(matrices)
        or matrices.dtype.kind not in "fiuc" or not np.all(np.isfinite(matrices))
    ):
        raise ValueError("coherency must have shape (N, 3, 3) with finite complex values")
    matrices = matrices.astype(np.complex128)
    if not np.allclose(matrices, matrices.conj().swapaxes(-1, -2), atol=1e-12, rtol=0):
        raise ValueError("coherency must be Hermitian")
    trace = np.trace(matrices, axis1=-2, axis2=-1).real
    if np.any(trace <= 0):
        raise ValueError("coherency must have positive trace")
    matrices /= trace[:, None, None]
    if np.any(np.linalg.eigvalsh(matrices) < -1e-12) or np.any(abs(matrices @ k_in) > 1e-12):
        raise ValueError("coherency must be positive semidefinite and transverse to k_in")
    return frozen(matrices)


def analyzer_weights(values):
    """Validate weights for the reported (s, p) intensity or analyzer sum."""
    weight = real_array(values, "analyzer_weights")
    if weight.shape != (2,) or np.any((weight < 0) | (weight > 1)):
        raise ValueError("analyzer_weights must contain s, p transmission probabilities in [0, 1]")
    return frozen(weight)


def jones_channels(xp, amplitude, incoming, outgoing):
    """Project a batch of lab Cartesian amplitudes into Jones coordinates."""
    return xp.einsum("...ai,...ij,bj->...ab", outgoing.conj(), amplitude, incoming)
