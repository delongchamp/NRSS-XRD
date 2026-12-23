"""Energy-dependent site responses in the reduced electron convention."""

from dataclasses import dataclass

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

    def __init__(self, energy_eV, factors, *, kind="custom"):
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
        object.__setattr__(self, "energy_eV", energies)
        object.__setattr__(self, "factors", frozen(values))
        object.__setattr__(self, "kind", kind)

    @classmethod
    def constant(cls, factor):
        """Make a scalar or tensor factor independent of energy."""
        return cls(None, factor)

    @classmethod
    def from_table(cls, energy_eV, f1, f2, *, kind):
        """Read a real/imaginary electron factor table with declared semantics."""
        return cls(energy_eV, electron_factor(f1, f2), kind=kind)

    def at(self, energy_eV):
        """Interpolate inside the native energy range while preserving scan order."""
        query = real_array(energy_eV, "energy_eV")
        wavelength_A(query)
        if self.energy_eV is None:
            return np.broadcast_to(self.factors, query.shape + self.factors.shape)
        minimum, maximum = self.energy_eV[[0, -1]]
        supported = (query >= np.nextafter(minimum, -np.inf)) & (query <= np.nextafter(maximum, np.inf))
        if not np.all(supported):
            raise ValueError(f"energy_eV {query[~supported].tolist()} outside [{minimum}, {maximum}] eV")
        columns = self.factors.reshape((len(self.energy_eV), -1))
        values = np.stack([np.interp(query, self.energy_eV, column) for column in columns.T], axis=-1)
        return values.reshape(query.shape + self.factors.shape[1:])
