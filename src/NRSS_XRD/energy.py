"""Ordered energy schedules and normalized bandwidth quadrature."""

from dataclasses import dataclass

import numpy as np

from .conventions import frozen, real_array, wavelength_A
from .optics import OpticalConstants


@dataclass(frozen=True, slots=True, eq=False, init=False)
class EnergySchedule:
    """Ordered energies in eV with explicit offsets and bandwidth weights."""

    energy_eV: np.ndarray
    calibrated_eV: np.ndarray
    nodes_eV: np.ndarray
    weights: np.ndarray
    offset_eV: float

    def __init__(self, energy_eV, *, offset_eV=0.0, bandwidth_sigma_eV=0.0, quadrature_order=5):
        centers = np.atleast_1d(real_array(energy_eV, "energy_eV"))
        offset = real_array(offset_eV, "offset_eV")
        if centers.ndim != 1 or not len(centers) or offset.ndim != 0:
            raise ValueError("energy_eV must be a nonempty vector with a scalar offset_eV")
        wavelength_A(centers)
        calibrated = centers + offset
        sigma = np.broadcast_to(real_array(bandwidth_sigma_eV, "bandwidth_sigma_eV"), centers.shape)
        if np.any(sigma < 0):
            raise ValueError("bandwidth_sigma_eV must be nonnegative")
        if isinstance(quadrature_order, bool) or not isinstance(quadrature_order, (int, np.integer)) or quadrature_order < 1:
            raise ValueError("quadrature_order must be a positive integer")
        if np.any(sigma):
            if quadrature_order < 2:
                raise ValueError("nonzero bandwidth needs quadrature_order of at least 2")
            nodes, weights = np.polynomial.hermite.hermgauss(quadrature_order)
            energies = calibrated[:, None] + np.sqrt(2.0) * sigma[:, None] * nodes
            weights /= np.sqrt(np.pi)
        else:
            energies, weights = calibrated[:, None], np.ones(1)
        wavelength_A(energies)
        object.__setattr__(self, "energy_eV", frozen(centers))
        object.__setattr__(self, "calibrated_eV", frozen(calibrated))
        object.__setattr__(self, "nodes_eV", frozen(energies))
        object.__setattr__(self, "weights", frozen(weights))
        object.__setattr__(self, "offset_eV", float(offset))

    def preflight(self, optics, *, max_native_step_eV=None):
        """Validate and sample live optical donors at every bandwidth node.

        An explicitly supplied largest acceptable donor spacing rejects
        interpolation across an undersampled feature in a covered window.
        """
        if not isinstance(optics, OpticalConstants):
            raise TypeError("optics must be OpticalConstants")
        values = optics.at(self.nodes_eV)
        if max_native_step_eV is not None:
            limit = real_array(max_native_step_eV, "max_native_step_eV")
            if limit.ndim != 0 or limit <= 0:
                raise ValueError("max_native_step_eV must be positive")
            if optics.energy_eV is not None:
                grid = optics.energy_eV + optics.energy_offset_eV
                indices = np.searchsorted(grid, self.nodes_eV)
                right = np.minimum(indices, len(grid) - 1)
                left = np.maximum(indices - 1, 0)
                interior = (grid[left] < self.nodes_eV) & (self.nodes_eV < grid[right])
                sparse = interior & (grid[right] - grid[left] > limit)
                if np.any(sparse):
                    raise ValueError(f"native response is undersampled at {self.nodes_eV[sparse].tolist()} eV")
        return values

    def average_intensity(self, intensity, *, valid=None):
        """Reduce intensity with leading axes (scan, node) and return support mass.

        Run the geometry and scattering at each node in ``nodes_eV``. The
        optional mask matches the intensity axes, without renormalizing
        missing support. A completely unsupported observation returns NaN.
        """
        values = np.asarray(intensity)
        if values.dtype.kind not in "fiu" or values.ndim < 2 or values.shape[:2] != self.nodes_eV.shape:
            raise ValueError("intensity must start with the schedule scan and node axes")
        active = np.ones(values.shape, bool) if valid is None else np.asarray(valid)
        if active.shape != values.shape or active.dtype.kind != "b":
            raise ValueError("valid must be boolean with the intensity shape")
        if np.any(~np.isfinite(values[active])) or np.any(values[active] < 0):
            raise ValueError("supported intensity must be finite and nonnegative")
        observed = np.einsum("sn...,n->s...", np.where(active, values, 0), self.weights)
        support = np.einsum("sn...,n->s...", active, self.weights)
        return np.where(support > 0, observed, np.nan), support
