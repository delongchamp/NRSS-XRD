"""Energy-dependent site responses in the reduced electron convention."""

from dataclasses import dataclass
import json

import numpy as np

from .conventions import electron_factor, frozen, real_array, wavelength_A


@dataclass(frozen=True, slots=True, eq=False, init=False)
class OpticalConstants:
    """Electron factors on a native energy grid, or an explicit constant factor.

    Complex values use f1 - i f2 when constructed from a tabulation.
    Tensor arrays have shape (N, 3, 3) and use transpose symmetry.
    """

    energy_eV: np.ndarray | None
    factors: np.ndarray
    kind: str
    scope: str
    quantity: str
    intervals_eV: np.ndarray | None
    valid_nodes: np.ndarray | None
    energy_offset_eV: float
    _metadata_json: str

    def __init__(
        self, energy_eV, factors, *, kind="custom", scope="site", quantity="electron_factors",
        intervals_eV=None, valid_nodes=None, energy_offset_eV=0.0, metadata=None,
    ):
        energies = None
        if energy_eV is not None:
            energies = real_array(energy_eV, "energy_eV")
            if energies.ndim != 1 or not len(energies) or np.any(np.diff(energies) <= 0):
                raise ValueError("energy_eV must be a strictly increasing nonempty vector")
            wavelength_A(energies)
            energies = frozen(energies)
        source = np.asarray(factors)
        if source.dtype.kind not in "fiuc" or not np.all(np.isfinite(source)):
            raise ValueError("factors must contain finite numerical electron factors")
        values = np.asarray(source, dtype=np.complex128)
        shape = () if energies is None else (len(energies),)
        if values.shape not in (shape, shape + (3, 3)):
            raise ValueError("factors must contain one scalar or one 3 by 3 matrix per energy")
        if values.shape == shape + (3, 3):
            if not np.allclose(values, values.swapaxes(-1, -2), atol=1e-13, rtol=0):
                raise ValueError("factors must be complex symmetric")
        if kind not in ("custom", "forward_total", "anomalous_correction"):
            raise ValueError("kind must be custom, forward_total or anomalous_correction")
        if scope not in ("site", "molecular", "bulk"):
            raise ValueError("scope must be site, molecular or bulk")
        if quantity not in ("electron_factors", "index_decrement", "susceptibility"):
            raise ValueError("quantity must be electron_factors, index_decrement or susceptibility")
        if (scope == "bulk") == (quantity == "electron_factors"):
            raise ValueError("bulk responses must use index_decrement or susceptibility; site responses use electrons")
        offset = real_array(energy_offset_eV, "energy_offset_eV")
        if offset.ndim != 0:
            raise ValueError("energy_offset_eV must be scalar")
        intervals, valid = None, None
        if energies is not None:
            windows = [[energies[0], energies[-1]]] if intervals_eV is None else intervals_eV
            intervals = real_array(windows, "intervals_eV")
            if (
                intervals.ndim != 2 or intervals.shape[1] != 2 or not len(intervals)
                or np.any(intervals[:, 1] < intervals[:, 0])
                or np.any(intervals[1:, 0] <= intervals[:-1, 1])
                or intervals[0, 0] < energies[0] or intervals[-1, 1] > energies[-1]
            ):
                raise ValueError("intervals_eV must be ordered disjoint closed windows within the native table")
            candidate = np.ones(len(energies), bool) if valid_nodes is None else np.asarray(valid_nodes)
            if candidate.dtype.kind != "b" or candidate.shape != energies.shape:
                raise ValueError("valid_nodes must be a boolean vector on the native energy grid")
            valid = frozen(candidate)
            intervals = frozen(intervals)
        elif intervals_eV is not None or valid_nodes is not None or offset != 0:
            raise ValueError("support windows, valid_nodes and offsets require an energy grid")
        object.__setattr__(self, "scope", scope)
        object.__setattr__(self, "quantity", quantity)
        object.__setattr__(self, "intervals_eV", intervals)
        object.__setattr__(self, "valid_nodes", valid)
        object.__setattr__(self, "energy_offset_eV", float(offset))
        object.__setattr__(self, "_metadata_json", json.dumps({} if metadata is None else metadata, allow_nan=False))
        object.__setattr__(self, "energy_eV", energies)
        object.__setattr__(self, "factors", frozen(values))
        object.__setattr__(self, "kind", kind)

    @classmethod
    def constant(cls, factor):
        """Make a scalar or tensor factor independent of energy."""
        return cls(None, factor)

    @classmethod
    def from_table(cls, energy_eV, f1, f2, *, kind, **kwargs):
        """Read an electron factor table with declared forward or correction semantics."""
        return cls(energy_eV, electron_factor(f1, f2), kind=kind, **kwargs)

    @classmethod
    def from_hdf5(cls, path, *, variant=None, response=None):
        """Read one named archived response or a legacy selected dielectric view."""
        from .optical_archive import read_response

        return read_response(path, variant=variant, response=response)

    @classmethod
    def from_henke(cls, path, *, kind="forward_total"):
        """Read an energy, f1, f2 tabulation with a Henke-style column header."""
        from .optical_archive import read_henke

        return read_henke(path, kind=kind)

    @classmethod
    def from_nrss_dict(cls, rows):
        """Import NRSS [delta_para, beta_para, delta_perp, beta_perp] values."""
        from .optical_archive import read_nrss_dict

        return read_nrss_dict(rows)

    def to_nrss_dict(self, energies=None):
        """Export a compatible bulk uniaxial response at the supplied energies."""
        from .optical_archive import to_nrss_dict

        return to_nrss_dict(self, energies)

    @property
    def metadata(self):
        """Return the response provenance, frame and normalization metadata."""
        return json.loads(self._metadata_json)

    def at(self, energy_eV):
        """Interpolate inside live support while preserving scan order.

        The offset maps nominal table energies to calibrated energies. Native
        rows outside a validity interval and masked rows never bridge a gap.
        """
        query = real_array(energy_eV, "energy_eV")
        wavelength_A(query)
        if self.energy_eV is None:
            return np.broadcast_to(self.factors, query.shape + self.factors.shape)
        grid = self.energy_eV + self.energy_offset_eV
        output = np.empty((query.size,) + self.factors.shape[1:], dtype=self.factors.dtype)
        covered = np.zeros(query.size, bool)
        flat = query.ravel()
        for lo, hi in self.intervals_eV:
            live = self.valid_nodes & (self.energy_eV >= lo) & (self.energy_eV <= hi)
            indices = np.flatnonzero(live)
            for segment in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1):
                if not len(segment):
                    continue
                native = grid[segment]
                select = (
                    (flat >= np.nextafter(native[0], -np.inf))
                    & (flat <= np.nextafter(native[-1], np.inf))
                    & ~covered
                )
                if np.any(select):
                    columns = self.factors[segment].reshape((len(native), -1))
                    values = np.stack([np.interp(flat[select], native, column) for column in columns.T], axis=-1)
                    output[select] = values.reshape((-1,) + self.factors.shape[1:])
                    covered[select] = True
        if not np.all(covered):
            raise ValueError(f"energy_eV {flat[~covered].tolist()} outside live support in eV")
        return output.reshape(query.shape + self.factors.shape[1:])


def atomic_f0(element, q_Ainv):
    """Evaluate Gemmi's International Tables 1992 neutral-atom form factor."""
    q = real_array(q_Ainv, "q_Ainv")
    if np.any(q < 0):
        raise ValueError("q_Ainv is a nonnegative angular momentum magnitude")
    coefficients = _it92_coefficients(element)
    s2 = (q / (4 * np.pi)) ** 2
    return np.sum(coefficients[:4] * np.exp(-s2[..., None] * coefficients[4:8]), axis=-1) + coefficients[8]


def _it92_coefficients(element):
    import gemmi

    species = gemmi.Element(element)
    if species.atomic_number == 0 or species.it92 is None:
        raise ValueError(f"no IT92 atomic form factor for element {element!r}")
    return np.asarray(species.it92.get_coefs())
