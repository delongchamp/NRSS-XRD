"""Coherent finite repeats without expanding the atomic motif."""

from dataclasses import dataclass

import numpy as np

from .conventions import cell_matrix, frozen, real_array
from .texture import Texture


@dataclass(frozen=True, slots=True, eq=False, init=False)
class FiniteDomain:
    """Coherent translated copies of one motif in crystal coordinates.

    ``repeat_vectors_A`` has repeat vectors in columns. ``repeats`` gives
    one positive integer count per vector and ``origin_A`` translates all
    copies. Each copy has the same atomic motif, orientations and site weights.
    """

    repeats: np.ndarray
    repeat_vectors_A: np.ndarray
    origin_A: np.ndarray

    def __init__(self, repeats, repeat_vectors_A, *, origin_A=(0, 0, 0)):
        counts = real_array(repeats, "repeats")
        if counts.shape != (3,) or np.any(counts != np.rint(counts)) or np.any((counts < 1) | (counts >= 2**53)):
            raise ValueError("repeats must supply three positive exactly representable integer counts")
        origin = real_array(origin_A, "origin_A")
        if origin.shape != (3,):
            raise ValueError("origin_A must be one Cartesian position")
        object.__setattr__(self, "repeats", frozen(counts.astype(np.int64)))
        object.__setattr__(self, "repeat_vectors_A", frozen(cell_matrix(repeat_vectors_A)))
        object.__setattr__(self, "origin_A", frozen(origin))

    @property
    def copies(self):
        """Number of coherently translated motifs."""
        return int(self.repeats[0]) * int(self.repeats[1]) * int(self.repeats[2])

    def amplitude(self, q_xyz):
        """Evaluate the dimensionless shape amplitude at crystal q in angular Å⁻¹."""
        q = real_array(q_xyz, "q_xyz")
        if q.ndim == 0 or q.shape[-1] != 3:
            raise ValueError("q_xyz must end in a Cartesian axis of length three")
        return shape_amplitude(np, q, self)


def shape_amplitude(xp, q_xyz, domain, *, include_origin=True):
    """Evaluate a phase-preserving sine ratio on the active numerical backend."""
    vectors = xp.asarray(domain.repeat_vectors_A, dtype=q_xyz.dtype)
    counts = xp.asarray(domain.repeats, dtype=q_xyz.dtype)
    phase = q_xyz @ vectors / (2 * xp.pi)
    phase -= xp.rint(phase)
    per_axis = counts * xp.sinc(counts * phase) / xp.sinc(phase) * xp.exp(-1j * xp.pi * (counts - 1) * phase)
    amplitude = xp.prod(per_axis, axis=-1)
    if include_origin:
        origin = xp.asarray(domain.origin_A, dtype=q_xyz.dtype)
        amplitude *= xp.exp(-1j * (q_xyz @ origin))
    return amplitude


@dataclass(frozen=True, slots=True, eq=False, init=False)
class PeakProfile:
    """Unit-mass anisotropic reciprocal envelope for an isolated intensity peak.

    FWHM values use angular Å⁻¹ along the three principal axes. The optional
    proper rotation maps principal axes to reciprocal Cartesian coordinates.
    ``lorentzian_fraction`` mixes the unit-mass Gaussian and Lorentzian
    products. Zero gives Gaussian and one gives Lorentzian.
    """

    fwhm_Ainv: np.ndarray
    rotation: np.ndarray
    lorentzian_fraction: float

    def __init__(self, fwhm_Ainv, *, rotation=None, lorentzian_fraction=0.):
        widths = real_array(fwhm_Ainv, "fwhm_Ainv")
        fraction = real_array(lorentzian_fraction, "lorentzian_fraction")
        if widths.shape != (3,) or np.any(widths <= 0):
            raise ValueError("fwhm_Ainv must give three strictly positive widths")
        if fraction.ndim != 0 or not 0 <= fraction <= 1:
            raise ValueError("lorentzian_fraction must be between 0 and 1")
        object.__setattr__(self, "fwhm_Ainv", frozen(widths))
        object.__setattr__(self, "rotation", Texture.single(rotation).rotation)
        object.__setattr__(self, "lorentzian_fraction", float(fraction))

    def density(self, delta_q_xyz):
        """Evaluate the volume density at Cartesian offsets from the peak center."""
        q = real_array(delta_q_xyz, "delta_q_xyz")
        if q.ndim == 0 or q.shape[-1] != 3:
            raise ValueError("delta_q_xyz must end in three Cartesian components")
        principal = q @ self.rotation
        fraction = self.lorentzian_fraction
        result = np.zeros(q.shape[:-1])
        if fraction < 1:
            sigma = self.fwhm_Ainv / np.sqrt(8 * np.log(2))
            result += (1 - fraction) * np.prod(np.exp(-0.5 * (principal / sigma)**2) / (np.sqrt(2 * np.pi) * sigma), axis=-1)
        if fraction > 0:
            halfwidth = self.fwhm_Ainv / 2
            result += fraction * np.prod(1 / (np.pi * halfwidth * (1 + (principal / halfwidth)**2)), axis=-1)
        return result

    def bin_mass(self, x_edges, y_edges, z_edges):
        """Integrate principal-axis bins with finite-range tails left unnormalized."""
        from scipy.special import ndtr

        edges = [np.asarray(value, dtype=float) for value in (x_edges, y_edges, z_edges)]
        if any(item.ndim != 1 or len(item) < 2 or np.any(np.isnan(item)) or np.any(item[1:] <= item[:-1]) for item in edges):
            raise ValueError("each edge vector must be strictly increasing")
        fraction = self.lorentzian_fraction
        result = np.zeros(tuple(len(grid) - 1 for grid in edges))
        if fraction < 1:
            sigma = self.fwhm_Ainv / np.sqrt(8 * np.log(2))
            masses = []
            for grid, width in zip(edges, sigma, strict=True):
                standardized = grid / width
                masses.append(np.where(standardized[:-1] > 0, -np.diff(ndtr(-standardized)), np.diff(ndtr(standardized))))
            result += (1 - fraction) * np.einsum("i,j,k->ijk", *masses)
        if fraction > 0:
            masses = [np.diff(np.arctan(2 * grid / width)) / np.pi for grid, width in zip(edges, self.fwhm_Ainv, strict=True)]
            result += fraction * np.einsum("i,j,k->ijk", *masses)
        return result
