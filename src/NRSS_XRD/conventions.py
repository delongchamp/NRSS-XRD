"""Units and signs used by the diffraction and optical solvers.

Direct cell vectors are columns. Fields use exp(-i omega t), with
q = k_out - k_in, a negative diffraction phase, and passive n = 1 - delta + i beta.
"""

from typing import Literal

import numpy as np


def complex_expm1(xp, value):
    """Evaluate a complex expm1 through backend-native real elementary functions."""
    sine = xp.sin(value.imag/2)
    scale = xp.exp(value.real)
    return (xp.expm1(value.real)-2*scale*sine**2)+1j*scale*xp.sin(value.imag)

LengthUnit = Literal["A", "nm"]
ReciprocalUnit = Literal["A^-1", "nm^-1"]
HC_EV_A = 12398.419843320026


def real_array(value, name):
    """Read a finite real array, rejecting an implicit loss of phase."""
    arr = np.asarray(value)
    if arr.dtype.kind not in "fiu" or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain finite real numbers")
    return arr.astype(np.float64, copy=False)


def frozen(array):
    """Copy a numeric array to a buffer that cannot be made writable."""
    array = np.asarray(array)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def length_A(value, unit: LengthUnit = "A"):
    """Convert a real length to Å."""
    if unit not in ("A", "nm"):
        raise ValueError("length unit must be 'A' or 'nm'")
    scale = 10 if unit == "nm" else 1
    return real_array(value, "length") * scale


def reciprocal_A(value, unit: ReciprocalUnit = "A^-1"):
    """Convert angular reciprocal lengths to Å⁻¹."""
    if unit not in ("A^-1", "nm^-1"):
        raise ValueError("reciprocal unit must be 'A^-1' or 'nm^-1'")
    scale = 0.1 if unit == "nm^-1" else 1
    return real_array(value, "reciprocal length") * scale


def wavelength_A(energy_eV):
    """Convert positive photon energies in eV to wavelengths in Å."""
    energy = real_array(energy_eV, "energy_eV")
    if np.any(energy <= 0):
        raise ValueError("energy_eV must be positive")
    return HC_EV_A / energy


def cell_matrix(cell, unit: LengthUnit = "A"):
    """Validate a right-handed, nonsingular matrix of direct cell columns."""
    matrix = length_A(cell, unit)
    if matrix.shape != (3, 3):
        raise ValueError("cell must have shape (3, 3) with vectors as columns")
    if np.linalg.slogdet(matrix)[0] <= 0 or np.linalg.matrix_rank(matrix) < 3:
        raise ValueError("cell must be right-handed and nonsingular")
    return matrix


def cartesian_A(cell, fractional):
    """Map fractional positions or direct [uvw] to Cartesian rows."""
    coordinates = real_array(fractional, "fractional")
    if coordinates.ndim == 0 or coordinates.shape[-1] != 3:
        raise ValueError("fractional must end in an xyz axis of length 3")
    return coordinates @ cell_matrix(cell).T


def reciprocal_vectors(cell, hkl):
    """Map signed Miller indices to Cartesian q in angular Å⁻¹."""
    indices = real_array(hkl, "hkl")
    if indices.ndim == 0 or indices.shape[-1] != 3:
        raise ValueError("hkl must end in an index axis of length 3")
    return 2 * np.pi * (indices @ np.linalg.inv(cell_matrix(cell)))


def d_spacing_A(cell, hkl):
    """Return plane spacings in Å, rejecting the forward 000 index."""
    magnitude = np.linalg.norm(reciprocal_vectors(cell, hkl), axis=-1)
    if np.any(magnitude == 0):
        raise ValueError("hkl=(0, 0, 0) has no plane spacing")
    return 2 * np.pi / magnitude


def unit_vector(value, name="vector"):
    """Normalize a finite real Cartesian vector."""
    vector = real_array(value, name)
    if vector.shape != (3,):
        raise ValueError(f"{name} must have shape (3,)")
    magnitude = np.linalg.norm(vector)
    if magnitude == 0 or not np.isfinite(magnitude):
        raise ValueError(f"{name} must have finite, nonzero length")
    return vector / magnitude


def rotation(axis, angle_deg):
    """Return the active, right-handed rotation about a Cartesian axis."""
    x, y, z = unit_vector(axis, "rotation axis")
    angle = real_array(angle_deg, "angle_deg")
    if angle.ndim != 0:
        raise ValueError("angle_deg must be a scalar")
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    sine, cosine = np.sin(np.deg2rad(angle)), np.cos(np.deg2rad(angle))
    return np.eye(3) + sine * skew + (1 - cosine) * (skew @ skew)


def diffraction_phase(q_xyz, positions_A):
    """Return exp(-i q·r) with q and position as arrays of Cartesian rows."""
    q = np.atleast_2d(real_array(q_xyz, "q_xyz"))
    positions = np.atleast_2d(real_array(positions_A, "positions_A"))
    if q.ndim != 2 or positions.ndim != 2 or q.shape[1] != 3 or positions.shape[1] != 3:
        raise ValueError("q_xyz and positions_A must have shape (N, 3)")
    return np.exp(-1j * (q @ positions.T))


def electron_factor(f1, f2):
    """Convert tabulated extinction-positive f2 to the reduced electron factor."""
    return real_array(f1, "f1") - 1j * real_array(f2, "f2")


def passive_index(delta, beta):
    """Build n from the physical decrement and positive extinction index."""
    beta = real_array(beta, "beta")
    if np.any(beta < 0):
        raise ValueError("beta must be nonnegative for a passive medium")
    return 1 - real_array(delta, "delta") + 1j * beta


def from_positive_phase(value):
    """Convert reduced factors, Cartesian amplitudes or Jones fields from +i phase."""
    return np.conj(np.asarray(value))
