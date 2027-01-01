"""Ordered joint spectral and angular illumination and rectangular footprint dose."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .conventions import frozen, real_array, wavelength_A
from .energy import EnergySchedule
from .experiments import Beam
from .polarization import transverse_frame


@dataclass(frozen=True, slots=True, eq=False, init=False)
class IlluminationSchedule:
    """Incoherent energy and direction nodes for each chronological scan slot.

    Angular offsets are radians in the incident tangent plane and use the
    exponential map of the reference unit ray. The first tangent axis is
    the projected angular_zero vector. Jones polarization and coherency
    follow the same shortest-arc rotation as the incoming ray.
    """

    beam: Beam
    energies: EnergySchedule
    nodes_eV: np.ndarray
    angular_offsets_rad: np.ndarray
    weights: np.ndarray
    directions: np.ndarray
    _transport: np.ndarray

    def __init__(self, beam, energies, *, angular_offsets_rad=((0., 0.),), weights=None,
                 angular_zero=None, joint_energy_offsets_eV=None):
        if not isinstance(beam, Beam) or not isinstance(energies, EnergySchedule):
            raise TypeError("supply a Beam and EnergySchedule")
        offsets = real_array(angular_offsets_rad, "angular_offsets_rad")
        count = len(energies.energy_eV)
        if offsets.ndim == 2 and offsets.shape[-1] == 2:
            offsets = np.broadcast_to(offsets, (count, *offsets.shape))
        if offsets.ndim != 3 or offsets.shape[0] != count or not offsets.shape[1] or offsets.shape[-1] != 2:
            raise ValueError("angular offsets must have shape (node, 2) or (scan, node, 2)")
        shape = offsets.shape[:2]
        weight = np.ones(shape) if weights is None else np.broadcast_to(real_array(weights, "weights"), shape)
        peak = weight.max(axis=1, keepdims=True)
        if np.any(weight < 0) or np.any(peak <= 0):
            raise ValueError("every scan must have positive total illumination weight")
        weight = weight/peak
        weight /= weight.sum(axis=1, keepdims=True)
        if joint_energy_offsets_eV is None:
            nodes = np.repeat(energies.nodes_eV, shape[1], axis=1)
            weight = (energies.weights[None, :, None]*weight[:, None, :]).reshape(nodes.shape)
            offsets = np.tile(offsets, (1, energies.nodes_eV.shape[1], 1))
        else:
            if energies.nodes_eV.shape[1] > 1:
                raise ValueError("joint energy offsets require a schedule with zero bandwidth")
            shifts = np.broadcast_to(real_array(joint_energy_offsets_eV, "joint_energy_offsets_eV"), shape)
            nodes = energies.calibrated_eV[:, None]+shifts
        wavelength_A(nodes[weight > 0])
        if angular_zero is None:
            angular_zero = np.eye(3)[np.argmin(abs(beam.k_in))]
        e1, e2 = transverse_frame(beam.k_in, angular_zero)
        transverse = offsets @ np.stack((e1, e2))
        rotvec = np.cross(beam.k_in, transverse)
        if np.any(np.linalg.norm(rotvec, axis=-1) >= np.pi):
            raise ValueError("angular offsets must have norm below pi radians")
        transport = Rotation.from_rotvec(rotvec.reshape(-1, 3)).as_matrix().reshape((*nodes.shape, 3, 3))
        object.__setattr__(self, "beam", beam)
        object.__setattr__(self, "energies", energies)
        object.__setattr__(self, "nodes_eV", frozen(nodes))
        object.__setattr__(self, "angular_offsets_rad", frozen(offsets))
        object.__setattr__(self, "weights", frozen(weight))
        object.__setattr__(self, "directions", frozen(transport @ beam.k_in))
        object.__setattr__(self, "_transport", frozen(transport))

    @classmethod
    def gaussian(cls, beam, energies, *, sigma_rad, angular_zero=None, order=5):
        """Use independent Gaussian angular standard deviations along the two tangent axes."""
        sigma = np.broadcast_to(real_array(sigma_rad, "sigma_rad"), (2,))
        if np.any(sigma < 0) or type(order) is not int or order < 2:
            raise ValueError("Gaussian angular spreads must be nonnegative and order must be at least two")
        nodes, weights = np.polynomial.hermite.hermgauss(order)
        rules = [(np.sqrt(2.)*s*nodes, weights/np.sqrt(np.pi)) if s > 0 else (np.array([0.]), np.ones(1))
                 for s in sigma]
        offsets = np.column_stack([x.ravel() for x in np.meshgrid(rules[0][0], rules[1][0], indexing="ij")])
        mass = np.outer(rules[0][1], rules[1][1]).ravel()
        return cls(beam, energies, angular_offsets_rad=offsets, weights=mass, angular_zero=angular_zero)

    def beam_at(self, scan, node):
        """Return the node's fixed laboratory direction and transported polarization."""
        transport = self._transport[scan, node]
        incoming = self.directions[scan, node]
        if self.beam.coherencies is not None:
            return Beam(incoming, coherency=transport @ self.beam.coherencies @ transport.T)
        if self.beam.explicit_fields is not None:
            return Beam(incoming, fields=self.beam.explicit_fields @ transport.T)
        return Beam(incoming, self.beam.polarization @ transport.T)

    def average_intensity(self, intensity, *, valid=None):
        """Return an unrenormalized power average and valid node mass for each output."""
        signal = np.asarray(intensity)
        if signal.ndim < 2 or signal.shape[:2] != self.weights.shape or signal.dtype.kind not in "fiu":
            raise ValueError("intensity must start with (scan, node) and be real")
        support = np.ones(signal.shape, bool) if valid is None else np.asarray(valid)
        if support.shape != signal.shape or support.dtype.kind != "b":
            raise ValueError("valid must be boolean with the intensity shape")
        mass = self.weights.reshape(self.weights.shape + (1,)*(signal.ndim-2))
        live = support & (mass > 0)
        if not np.isfinite(signal[live]).all() or np.any(signal[live] < 0):
            raise ValueError("valid node intensities must be finite and nonnegative")
        coverage = (live*mass).sum(axis=1)
        result = (np.where(live, signal, 0.)*mass).sum(axis=1)
        return np.where(coverage > 0, result, np.nan), coverage

    def dose(self, exposure_s, *, sample_length_mm, beam_height_mm, photon_flux_hz=None,
             monitor=None, monitor_photons_per_count=None, absorption_fraction=None,
             beam_width_mm=None, irradiated_mass_kg=None):
        """Account for a centered uniform rectangular grazing beam and independent absorption.

        Give a photon flux or a time-integrated monitor. Without monitor
        calibration the weights are in monitor counts. Absorption must be
        supplied explicitly, and dose in Gy requires irradiated mass in kg.
        With beam width specified, absorbed fluence uses the union of the
        nested illuminated sample rectangles in each scan slot.
        """
        import xarray as xr

        shape = self.weights.shape
        duration = np.broadcast_to(real_array(exposure_s, "exposure_s"), shape[:1])
        geometry = real_array([sample_length_mm, beam_height_mm], "sample length and beam height")
        if geometry.shape != (2,) or np.any(geometry <= 0) or np.any(duration <= 0):
            raise ValueError("sample length, beam height and exposure must be positive")
        length, height = geometry
        if (photon_flux_hz is None) == (monitor is None) or (monitor is None and monitor_photons_per_count is not None):
            raise ValueError("choose either photon flux or monitor; calibration applies only to monitor")
        photons = photon_flux_hz is not None or monitor_photons_per_count is not None
        if photon_flux_hz is not None:
            amounts = real_array(photon_flux_hz, "photon_flux_hz")*duration
        else:
            calibration = 1. if monitor_photons_per_count is None else real_array(monitor_photons_per_count, "monitor calibration")
            if np.ndim(calibration) or calibration <= 0:
                raise ValueError("monitor calibration must be a positive scalar")
            amounts = real_array(monitor, "monitor")*calibration
        amounts = np.broadcast_to(real_array(amounts, "incident exposure weight"), shape[:1])
        if np.any(amounts < 0) or (photons and (beam_width_mm is not None or irradiated_mass_kg is not None)
                                  and absorption_fraction is None):
            raise ValueError("incident weight must be nonnegative and absorbed dose needs absorption_fraction")
        if (irradiated_mass_kg is not None or beam_width_mm is not None) and not photons:
            raise ValueError("absolute dose or fluence requires photon calibration")
        active = self.weights > 0
        sine = -self.directions[..., 2]
        if np.any(sine[active] <= 0):
            raise ValueError("active illumination must be downward relative to the sample")
        intercept = np.where(active, np.minimum(1., length*sine/height), 0.)
        incidence = amounts[:, None]*self.weights
        caught = incidence*intercept
        units = "photons" if photons else "monitor counts"
        dataset = xr.Dataset(
            {
                "k_in_unit": (("scan", "node", "xyz"), self.directions),
                "incident_weight": (("scan", "node"), incidence, {"units": units}),
                "intercepted_weight": (("scan", "node"), caught, {"units": units}),
                "intercepted_fraction": (("scan", "node"), intercept),
                "exposure_s": ("scan", duration, {"units": "s"}),
                "cumulative_exposure_s": ("scan", np.cumsum(duration), {"units": "s"}),
            },
            coords={"scan": np.arange(shape[0]), "node": np.arange(shape[1]), "xyz": list("xyz"),
                    "energy_eV": ("scan", self.energies.energy_eV, {"units": "eV"}),
                    "node_energy_eV": (("scan", "node"), self.nodes_eV, {"units": "eV"})},
            attrs={"footprint": "centered uniform rectangular grazing beam"},
        )
        if absorption_fraction is not None:
            absorbed_fraction = np.broadcast_to(real_array(absorption_fraction, "absorption_fraction"), shape)
            if np.any((absorbed_fraction < 0) | (absorbed_fraction > 1)):
                raise ValueError("absorption_fraction must be between zero and one")
            absorbed = caught*absorbed_fraction
            dataset["absorbed_weight"] = (("scan", "node"), absorbed, {"units": units})
            if photons:
                joules = (absorbed*self.nodes_eV*1.602176634e-19).sum(axis=1)
                dataset["absorbed_energy_J"] = ("scan", joules, {"units": "J"})
                dataset["cumulative_absorbed_energy_J"] = ("scan", np.cumsum(joules), {"units": "J"})
                if beam_width_mm is not None:
                    width = real_array(beam_width_mm, "beam_width_mm")
                    if width.ndim or width <= 0:
                        raise ValueError("beam_width_mm must be a positive scalar")
                    illuminated = np.where(active, np.minimum(length, height/np.where(active, sine, 1.)), 0.)
                    area_m2 = illuminated.max(axis=1)*width*1e-6
                    dataset["illuminated_area_m2"] = ("scan", area_m2, {"units": "m^2"})
                    dataset["absorbed_fluence_J_per_m2"] = ("scan", joules/area_m2, {"units": "J/m^2"})
                if irradiated_mass_kg is not None:
                    mass = real_array(irradiated_mass_kg, "irradiated_mass_kg")
                    if mass.ndim or mass <= 0:
                        raise ValueError("irradiated_mass_kg must be a positive scalar")
                    dataset["absorbed_dose_Gy"] = ("scan", joules/mass, {"units": "Gy"})
                    dataset["cumulative_dose_Gy"] = ("scan", np.cumsum(joules)/mass, {"units": "Gy"})
        return dataset
