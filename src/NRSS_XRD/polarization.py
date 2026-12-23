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


def analyzer_reference(value):
    """Validate a named outgoing basis or a laboratory first-axis reference."""
    if value is None:
        return None
    if isinstance(value, str):
        if value not in ("scattering_plane", "surface"):
            raise ValueError("analyzer_basis must be 'scattering_plane', 'surface' or a laboratory vector")
        return value
    return frozen(unit_vector(value, "analyzer_basis"))


def surface_azimuth(rays, *, reciprocal=False):
    """Return the planar ray azimuth with a fixed convention at normal incidence."""
    x, y = rays[..., 0], rays[..., 1]
    azimuth = np.arctan2(-y, -x) if reciprocal else np.arctan2(y, x)
    return np.where((x == 0) & (y == 0), -np.pi if reciprocal else 0., azimuth)


def outgoing_analyzers(k_in, k_out, selection, *, default, scattering_s=None):
    """Resolve real transverse analyzer rows and their laboratory convention."""
    basis = default if selection is None else selection
    if isinstance(basis, str) and basis == "surface":
        phi = surface_azimuth(k_out, reciprocal=True)
        s = np.stack([np.sin(phi), -np.cos(phi), np.zeros_like(phi)], axis=-1)
        return np.stack([s, np.cross(k_out, s)], axis=-2), {
            "convention": "surface",
            "first_axis": "surface azimuthal s; normal exit uses lab +y",
            "second_axis": "k_out cross s",
        }
    if isinstance(basis, str):
        if scattering_s is None:
            reference = np.eye(3)[np.argmin(abs(k_in))]
            _, fallback = transverse_frame(k_in, reference)
            cross = np.cross(k_in, k_out)
            scattering_s = np.where(np.linalg.norm(cross, axis=-1, keepdims=True) < 1e-12, fallback, cross)
        reference = scattering_s
        attrs = {
            "convention": "scattering_plane",
            "first_axis": "incident cross outgoing; collinear uses scattering plane or least-aligned lab axis",
            "second_axis": "s cross k_out",
        }
    else:
        reference = basis
        attrs = {
            "convention": "laboratory",
            "first_axis": "projected lab reference; parallel uses least-aligned lab axis",
            "reference_xyz": basis.tolist(),
            "second_axis": "s cross k_out",
        }
    s = reference - (reference * k_out).sum(axis=-1, keepdims=True) * k_out
    norm = np.linalg.norm(s, axis=-1, keepdims=True)
    missing = norm < 1e-12
    axis = np.eye(3)[np.argmin(abs(k_out), axis=-1)]
    fallback = axis - (axis * k_out).sum(axis=-1, keepdims=True) * k_out
    s = np.where(missing, fallback / np.linalg.norm(fallback, axis=-1, keepdims=True), s / np.where(missing, 1., norm))
    return analyzer_vectors(k_out, s), attrs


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
