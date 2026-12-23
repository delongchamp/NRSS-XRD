"""Immutable experiment descriptions and fixed laboratory polarization."""

from dataclasses import dataclass

import numpy as np

from .conventions import frozen, real_array, reciprocal_A, unit_vector


@dataclass(frozen=True, slots=True, eq=False, init=False)
class Beam:
    """Incident propagation direction and one transverse Jones vector in lab XYZ."""

    k_in: np.ndarray
    polarization: np.ndarray

    def __init__(self, k_in=(0, 0, 1), polarization=(1, 0, 0)):
        direction = unit_vector(k_in, "k_in")
        field = np.asarray(polarization)
        if field.shape != (3,) or field.dtype.kind not in "fiuc" or not np.all(np.isfinite(field)):
            raise ValueError("polarization must be a finite real or complex Cartesian vector")
        norm = np.linalg.norm(field)
        if not np.isfinite(norm) or norm == 0 or abs(direction @ field) > 1e-12 * norm:
            raise ValueError("polarization must be nonzero and transverse to k_in")
        object.__setattr__(self, "k_in", frozen(direction))
        object.__setattr__(self, "polarization", frozen(np.asarray(field, complex) / norm))

    @classmethod
    def grazing(cls, incidence_deg, polarization="s"):
        """Set incidence below the film plane in +x with s along +y."""
        angle = real_array(incidence_deg, "incidence_deg")
        if angle.ndim != 0 or not 0 <= angle <= 90:
            raise ValueError("incidence_deg must be between 0 and 90 degrees")
        alpha = np.deg2rad(angle)
        direction = (np.cos(alpha), 0, -np.sin(alpha))
        s = (0, 1, 0)
        if polarization == "s":
            return cls(direction, s)
        if polarization == "p":
            return cls(direction, np.cross(s, direction))
        raise ValueError("polarization must be 's' or 'p'")

    def fields(self, angles_deg):
        """Rotate the Jones field actively around k_in for each scan-independent channel."""
        angle = np.deg2rad(angles_deg)
        return np.cos(angle)[:, None] * self.polarization + np.sin(angle)[:, None] * np.cross(
            self.k_in, self.polarization
        )


def signed_indices(hkl):
    """Normalize a non-empty list of signed, integer Miller indices."""
    indices = np.atleast_2d(real_array(hkl, "hkl"))
    if indices.ndim != 2 or indices.shape[1] != 3 or not len(indices):
        raise ValueError("hkl must have shape (N, 3)")
    if np.any(indices != np.rint(indices)) or np.any(np.abs(indices) >= 2**63):
        raise ValueError("hkl must contain signed integers in int64 range")
    return frozen(indices.astype(np.int64))


@dataclass(frozen=True, slots=True, eq=False)
class Experiment:
    """An observable and its required reciprocal-space samples."""

    observable: str
    solver: str = "born"
    q_xyz: np.ndarray | None = None
    hkl: np.ndarray | None = None
    roll_zero_uvw: np.ndarray | None = None

    def __post_init__(self):
        if self.solver != "born":
            raise ValueError("solver must be 'born' for direct structure factors")
        if self.observable == "at_q":
            if self.q_xyz is None or self.hkl is not None or self.roll_zero_uvw is not None:
                raise ValueError("at_q requires q_xyz")
            q = np.atleast_2d(real_array(self.q_xyz, "q_xyz"))
            if q.ndim != 2 or q.shape[1] != 3 or not len(q):
                raise ValueError("q_xyz must have shape (N, 3)")
            object.__setattr__(self, "q_xyz", frozen(q))
        elif self.observable in ("structure_factors", "track_bragg"):
            if self.hkl is None or self.q_xyz is not None:
                raise ValueError(f"{self.observable} requires hkl")
            object.__setattr__(self, "hkl", signed_indices(self.hkl))
            if np.any(np.all(self.hkl == 0, axis=1)):
                raise ValueError("hkl=(0, 0, 0) has no reflection; use at_q for the forward factor")
            if self.observable == "track_bragg":
                object.__setattr__(self, "roll_zero_uvw", frozen(unit_vector(self.roll_zero_uvw, "roll_zero_uvw")))
        else:
            raise ValueError(f"unknown experiment observable {self.observable!r}")

    @classmethod
    def at_q(cls, q_xyz, *, unit="A^-1", solver="born"):
        """Evaluate amplitude at signed Cartesian q samples in crystal coordinates."""
        return cls("at_q", solver, reciprocal_A(q_xyz, unit))

    @classmethod
    def structure_factors(cls, hkl, *, solver="born"):
        """Evaluate amplitude at signed reciprocal lattice indices."""
        return cls("structure_factors", solver, hkl=hkl)

    @classmethod
    def track_bragg(cls, hkl, *, roll_zero_uvw, solver="born"):
        """Describe a separate tracked Bragg observation per signed reflection."""
        return cls("track_bragg", solver, hkl=hkl, roll_zero_uvw=roll_zero_uvw)


@dataclass(frozen=True, slots=True, eq=False, init=False)
class Texture:
    """One proper rotation from crystal to specimen."""

    rotation: np.ndarray

    def __init__(self, rotation=None):
        matrix = np.eye(3) if rotation is None else real_array(rotation, "texture rotation")
        if (
            matrix.shape != (3, 3)
            or not np.allclose(matrix.T @ matrix, np.eye(3), rtol=0, atol=1e-12)
            or np.linalg.det(matrix) <= 0
        ):
            raise ValueError("texture rotation must be a proper orthonormal matrix")
        object.__setattr__(self, "rotation", frozen(matrix))

    @classmethod
    def single(cls, rotation=None):
        """Describe a single crystal pose with unit probability."""
        return cls(rotation)
