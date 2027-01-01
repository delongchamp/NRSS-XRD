"""Immutable sample geometry with individually identified sites."""

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .conventions import cell_matrix, frozen, length_A, real_array


@dataclass(frozen=True, slots=True)
class _DerivedProvenance:
    source: object | None
    transformations: tuple


@dataclass(frozen=True, slots=True, eq=False, init=False)
class Crystal:
    """Site positions, occupancies and Cartesian displacement covariances."""

    positions_A: np.ndarray
    site_ids: tuple[str, ...]
    elements: tuple[str, ...]
    occupancy: np.ndarray
    displacement_A2: np.ndarray
    cell_A: np.ndarray | None
    fractional: np.ndarray | None
    provenance: object | None

    def __init__(
        self, positions, *, unit="A", site_ids=None, elements=None, occupancy=None,
        displacement_A2=None, B_iso_A2=None, cell=None, fractional=False, provenance=None,
    ):
        matrix = cell_matrix(cell, unit) if cell is not None else None
        coordinates = real_array(positions, "positions")
        if coordinates.ndim != 2 or coordinates.shape[1] != 3 or not len(coordinates):
            raise ValueError("positions must have shape (N, 3), with at least one site")
        if fractional and matrix is None:
            raise ValueError("cell is required for fractional positions")
        if fractional:
            cartesian = coordinates @ matrix.T
            fractional_positions = coordinates
        else:
            cartesian = length_A(coordinates, unit)
            fractional_positions = None if matrix is None else np.linalg.solve(matrix, cartesian.T).T
        count = len(cartesian)
        labels = tuple(f"site_{i}" for i in range(count)) if site_ids is None else tuple(site_ids)
        species = ("",) * count if elements is None else tuple(elements)
        if len(labels) != count or any(not isinstance(x, str) or not x for x in labels):
            raise ValueError("site_ids must contain one nonempty label per site")
        if len(set(labels)) != count:
            raise ValueError("site_ids must be unique")
        if len(species) != count or any(not isinstance(x, str) for x in species):
            raise ValueError("elements must contain one string per site")
        weights = np.ones(count) if occupancy is None else real_array(occupancy, "occupancy")
        if weights.shape != (count,) or np.any((weights < 0) | (weights > 1)):
            raise ValueError("occupancy must contain one number in [0, 1] per site")
        if displacement_A2 is not None and B_iso_A2 is not None:
            raise ValueError("use one of displacement_A2 or B_iso_A2")
        covariance = np.zeros((count, 3, 3))
        if B_iso_A2 is not None:
            b_iso = real_array(B_iso_A2, "B_iso_A2")
            if b_iso.shape != (count,) or np.any(b_iso < 0):
                raise ValueError("B_iso_A2 must contain one nonnegative number per site")
            covariance = b_iso[:, None, None] / (8 * np.pi**2) * np.eye(3)
        if displacement_A2 is not None:
            covariance = real_array(displacement_A2, "displacement_A2")
            if covariance.shape != (count, 3, 3):
                raise ValueError("displacement_A2 must have shape (N, 3, 3)")
            if not np.allclose(covariance, covariance.swapaxes(-1, -2), atol=1e-13, rtol=0):
                raise ValueError("displacement_A2 must be symmetric in Cartesian coordinates")
            if np.any(np.linalg.eigvalsh(covariance) < -1e-13):
                raise ValueError("displacement_A2 must be positive semidefinite")
        object.__setattr__(self, "provenance", provenance)
        object.__setattr__(self, "positions_A", frozen(cartesian))
        object.__setattr__(self, "site_ids", labels)
        object.__setattr__(self, "elements", species)
        object.__setattr__(self, "occupancy", frozen(weights))
        object.__setattr__(self, "displacement_A2", frozen(covariance))
        object.__setattr__(self, "cell_A", None if matrix is None else frozen(matrix))
        object.__setattr__(self, "fractional", None if fractional_positions is None else frozen(fractional_positions))

    @property
    def _cif_provenance(self):
        from .cif import CIFProvenance

        source = self.provenance
        if isinstance(source, _DerivedProvenance):
            source = source.source
        return source if isinstance(source, CIFProvenance) else None

    @classmethod
    def from_arrays(cls, positions, **kwargs):
        """Construct a finite or periodic crystal from site arrays."""
        return cls(positions, **kwargs)

    @classmethod
    def from_cif(cls, path, *, symmetry="expand", x_hkl=None, z_uvw=None, block_name=None):
        """Read a CIF and retain parent labels, expansion and source identity.

        The default ``symmetry="expand"`` applies the declared or explicit
        space group and consolidates coincident special-position mates.
        Use ``symmetry="p1"`` for a structure declared P1. Fractional positions
        are kept without wrapping. Direct cell vectors are columns in Å.

        Supply both ``x_hkl`` and ``z_uvw`` to orient the crystal Cartesian frame.
        The former chooses a reciprocal direction for x; the latter chooses a
        direct direction for z. They must be orthogonal. Use ``block_name``
        to select a block when the file is ambiguous. Invalid cells, inconsistent
        operations and unsupported symmetry settings raise errors.
        """
        from .cif import read_cif

        return read_cif(path, symmetry=symmetry, x_hkl=x_hkl, z_uvw=z_uvw, block_name=block_name)

    @classmethod
    def from_file(cls, path, **kwargs):
        """Read a CIF or one structure frame from a molecular file or trajectory."""
        if Path(path).suffix.lower() == ".cif":
            return cls.from_cif(path, **kwargs)
        from .molecular import read_molecular_frames

        frame = kwargs.pop("frame", 0)
        if isinstance(frame, bool) or not isinstance(frame, (int, np.integer)) or frame < 0:
            raise ValueError("frame must be a nonnegative integer")
        with closing(read_molecular_frames(path, frame_slice=slice(frame, frame + 1), **kwargs)) as stream:
            snapshot = next(stream, None)
        if snapshot is None:
            raise ValueError(f"file has no molecular frame {frame}")
        return snapshot.crystal
