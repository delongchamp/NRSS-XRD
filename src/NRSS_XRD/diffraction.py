"""NRSS-style public lifecycle for direct tensor diffraction experiments."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
import hashlib
import json
import platform
from time import perf_counter
from types import MappingProxyType

import numpy as np

from . import __version__
from .backends import available_backends, get_backend_info, known_backends, resolve_backend
from .conventions import d_spacing_A, frozen, real_array, reciprocal_vectors, wavelength_A
from .crystal import Crystal
from .experiments import Beam, Experiment, Texture
from .optics import OpticalConstants
from .results import DiffractionResult, write_netcdf, write_run_config
from .solvers import direct_amplitudes

__all__ = [
    "Beam", "Crystal", "Diffraction", "DiffractionResult", "Experiment", "Material",
    "OpticalConstants", "PreparedDiffraction", "SiteMap", "Texture",
]


@dataclass(frozen=True, slots=True)
class Material:
    """Associate a positive integer material ID with an optical response."""

    materialID: int
    name: str
    optical_constants: OpticalConstants

    def __post_init__(self):
        if isinstance(self.materialID, (bool, np.bool_)) or not isinstance(self.materialID, (int, np.integer)):
            raise ValueError("materialID must be a positive integer")
        if self.materialID <= 0:
            raise ValueError("materialID must be a positive integer")
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("material name must be nonempty")
        if not isinstance(self.optical_constants, OpticalConstants):
            raise TypeError("optical_constants must be OpticalConstants")


@dataclass(frozen=True, slots=True, init=False)
class SiteMap:
    """Explicit mapping of every stable site ID to a material ID."""

    by_site: Mapping

    def __init__(self, by_site):
        if not isinstance(by_site, Mapping):
            raise TypeError("assignments must map site IDs to material IDs")
        for name, material in by_site.items():
            if not isinstance(name, str) or not name:
                raise ValueError("assignments keys must be nonempty site IDs")
            if isinstance(material, (bool, np.bool_)) or not isinstance(material, (int, np.integer)) or material <= 0:
                raise ValueError(f"assignments[{name!r}] must name a positive material ID")
        object.__setattr__(self, "by_site", MappingProxyType(dict(by_site)))


def _config(config):
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping")
    unknown = config.keys() - {"Energies", "EAngleRotation"}
    if unknown:
        raise ValueError(f"unknown config field {next(iter(unknown))!r}")
    energies = real_array(config.get("Energies", ()), "Energies")
    if energies.ndim != 1 or not len(energies):
        raise ValueError("Energies must be a nonempty one-dimensional vector in eV")
    if np.any(energies <= 0):
        raise ValueError("Energies must be positive in eV")
    schedule = real_array(config.get("EAngleRotation", (0, 1, 0)), "EAngleRotation")
    if schedule.shape != (3,):
        raise ValueError("EAngleRotation must be [start, step, end] in degrees")
    start, step, end = schedule
    if step == 0 or (end - start) * step < 0:
        raise ValueError("EAngleRotation requires a nonzero step in the direction from start to end")
    ratio = (end - start) / step
    if not np.isfinite(ratio) or ratio > np.iinfo(np.intp).max:
        raise ValueError("EAngleRotation produces an unrepresentable number of angles")
    return tuple(energies.tolist()), tuple(schedule.tolist())


def _angles(schedule):
    start, step, end = schedule
    ratio = (end - start) / step
    return start + np.arange(int(np.floor(np.nextafter(ratio, np.inf))) + 1) * step


def _options(options):
    if not isinstance(options, Mapping):
        raise TypeError("backend_options must be a mapping")
    unexpected = options.keys() - {"precision", "workspace_bytes", "device"}
    if unexpected:
        raise ValueError(f"unknown backend_options field {next(iter(unexpected))!r}")
    precision = options.get("precision", "double")
    if precision not in ("double", "single"):
        raise ValueError("backend_options.precision must be 'double' or 'single'")
    workspace = options.get("workspace_bytes", 256 * 1024**2)
    if isinstance(workspace, bool) or not isinstance(workspace, int) or workspace <= 0:
        raise ValueError("backend_options.workspace_bytes must be a positive integer")
    device = options.get("device")
    if device is not None and (isinstance(device, bool) or not isinstance(device, int) or device < 0):
        raise ValueError("backend_options.device must be a nonnegative integer")
    return MappingProxyType({"precision": precision, "workspace_bytes": workspace, "device": device})


def _checksum(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        value = np.asarray(array)
        little_endian = np.ascontiguousarray(value, dtype=value.dtype.newbyteorder("<"))
        digest.update(json.dumps([value.shape, little_endian.dtype.str]).encode())
        digest.update(little_endian.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True, slots=True, eq=False)
class PreparedDiffraction:
    """A captured run plan independent of future edits to its owner."""

    crystal: Crystal
    experiment: Experiment
    beam: Beam
    texture: Texture
    energies: np.ndarray
    angles_deg: np.ndarray
    q_xyz: np.ndarray
    factors: np.ndarray
    backend: object
    options: Mapping
    metadata_json: str

    def run(self):
        """Execute the immutable plan and return native arrays."""
        if self.experiment.observable == "track_bragg":
            raise NotImplementedError("track_bragg requires the tracked geometry solver")
        started = perf_counter()
        backend = self.backend
        xp = backend.xp
        with backend.context():
            amplitude = direct_amplitudes(
                backend, self.crystal.positions_A, self.crystal.occupancy, self.crystal.displacement_A2,
                self.q_xyz, self.factors, self.options["precision"], self.options["workspace_bytes"],
            )
            dimension = "ray" if self.experiment.hkl is None else "reflection"
            dims = ("scan", dimension)
            variables = {}
            if self.factors.ndim == 2:
                variables["F_scalar"] = (dims, amplitude, {"units": "electron"})
                variables["I_raw"] = (dims, xp.abs(amplitude) ** 2, {"units": "electron^2"})
                variables["F_crystal"] = (
                    dims + ("cartesian_out", "cartesian_in"),
                    amplitude[..., None, None] * xp.eye(3, dtype=amplitude.dtype),
                    {"units": "electron"},
                )
            else:
                variables["F_crystal"] = (
                    dims + ("cartesian_out", "cartesian_in"), amplitude, {"units": "electron"}
                )
            variables["valid"] = (dims, xp.ones(amplitude.shape[:2], dtype=bool), {})
            variables["support"] = (dims, xp.ones(amplitude.shape[:2], dtype=bool), {})
            backend.synchronize()
        coordinates = {
            "scan": np.arange(len(self.energies)),
            "energy_eV": ("scan", self.energies, {"units": "eV"}),
            dimension: np.arange(len(self.q_xyz)),
            "q_xyz": ((dimension, "xyz"), self.q_xyz, {"units": "A^-1", "frame": "crystal"}),
            "xyz": ["x", "y", "z"],
            "cartesian_out": ["x", "y", "z"],
            "cartesian_in": ["x", "y", "z"],
        }
        if self.experiment.hkl is not None:
            for axis, index in zip("hkl", self.experiment.hkl.T, strict=True):
                coordinates[axis] = (dimension, index)
            coordinates["d_A"] = (
                dimension, d_spacing_A(self.crystal.cell_A, self.experiment.hkl), {"units": "A"}
            )
        metadata = json.loads(self.metadata_json)
        metadata["timings_s"]["solve"] = perf_counter() - started
        return DiffractionResult(variables, coordinates, json.dumps(metadata, sort_keys=True), backend)


class Diffraction:
    """Own an immutable sample, run settings and the last successful result."""

    def __init__(
        self, crystal, materials, assignments, config, *, experiment, beam=None, texture=None,
        backend="numpy", backend_options=None, numMaterial=None,
    ):
        self._prepared = None
        self._result = None
        self._timings = {}
        self.crystal = crystal
        self.experiment = experiment
        self.beam = Beam() if beam is None else beam
        self.texture = Texture.single() if texture is None else texture
        self.config = config
        if not isinstance(materials, Mapping) or not materials:
            raise TypeError("materials must be a nonempty mapping of positive IDs to Material")
        registry = {}
        for key, material in materials.items():
            if isinstance(key, (bool, np.bool_)) or not isinstance(key, (int, np.integer)):
                raise ValueError(f"materials key {key!r} must be a positive integer")
            if not isinstance(material, Material) or key != material.materialID:
                raise ValueError(f"materials[{key!r}] must match Material.materialID")
            registry[int(key)] = material
        if numMaterial is not None and (
            isinstance(numMaterial, (bool, np.bool_))
            or not isinstance(numMaterial, (int, np.integer))
            or numMaterial != len(registry)
        ):
            raise ValueError("numMaterial must equal the number of materials")
        self._materials = MappingProxyType(registry)
        self.assignments = assignments
        self._backend_options = _options({} if backend_options is None else backend_options)
        self.backend = backend

    def _invalidate(self):
        self._prepared = None
        self._result = None
        self._timings = {}

    @property
    def crystal(self):
        return self._crystal

    @crystal.setter
    def crystal(self, value):
        if not isinstance(value, Crystal):
            raise TypeError("crystal must be a Crystal")
        if hasattr(self, "_assignments"):
            self._validate_sites(value, self._assignments, self._materials)
        self._crystal = value
        self._invalidate()

    @property
    def experiment(self):
        return self._experiment

    @experiment.setter
    def experiment(self, value):
        if not isinstance(value, Experiment):
            raise TypeError("experiment must be an Experiment")
        self._experiment = value
        self._invalidate()

    @property
    def beam(self):
        return self._beam

    @beam.setter
    def beam(self, value):
        if not isinstance(value, Beam):
            raise TypeError("beam must be a Beam")
        self._beam = value
        self._invalidate()

    @property
    def texture(self):
        return self._texture

    @texture.setter
    def texture(self, value):
        if not isinstance(value, Texture):
            raise TypeError("texture must be a Texture")
        self._texture = value
        self._invalidate()

    @property
    def materials(self):
        return self._materials

    @property
    def numMaterial(self):
        return len(self._materials)

    @property
    def assignments(self):
        return self._assignments

    @assignments.setter
    def assignments(self, value):
        assignments = value if isinstance(value, SiteMap) else SiteMap(value)
        self._validate_sites(self.crystal, assignments, self._materials)
        self._assignments = assignments
        self._invalidate()

    @staticmethod
    def _validate_sites(crystal, assignments, materials):
        assigned = assignments.by_site
        expected = set(crystal.site_ids)
        missing, unknown = expected - assigned.keys(), assigned.keys() - expected
        if missing or unknown:
            raise ValueError(f"assignments missing sites {sorted(missing)}; unknown sites {sorted(unknown)}")
        for name, material in assigned.items():
            if material not in materials:
                raise ValueError(f"assignments[{name!r}] refers to unknown material {material}")

    @property
    def config(self):
        return MappingProxyType({"Energies": self.Energies, "EAngleRotation": self.EAngleRotation})

    @config.setter
    def config(self, value):
        energies, angles = _config(value)
        if hasattr(self, "_assignments"):
            self._sample_materials(energies)
        self._energies, self._angle_schedule = energies, angles
        self._invalidate()

    @property
    def Energies(self):
        """Ordered energy scan in eV, including repeats."""
        return self._energies

    @Energies.setter
    def Energies(self, value):
        self.config = {"Energies": value, "EAngleRotation": self.EAngleRotation}

    @property
    def EAngleRotation(self):
        """Incident polarization schedule as (start, step, end) in degrees."""
        return self._angle_schedule

    @EAngleRotation.setter
    def EAngleRotation(self, value):
        self.config = {"Energies": self.Energies, "EAngleRotation": value}

    @property
    def backend(self):
        return self._backend.name

    @backend.setter
    def backend(self, value):
        selected = resolve_backend(value, self.backend_options["device"])
        self._backend = selected
        self._invalidate()

    @property
    def backend_options(self):
        return self._backend_options

    @backend_options.setter
    def backend_options(self, value):
        options = _options(value)
        selected = resolve_backend(self.backend, options["device"])
        self._backend_options = options
        self._backend = selected
        self._invalidate()

    @property
    def backend_info(self):
        return get_backend_info(self.backend, device=self._backend.device)

    @property
    def backend_timings(self):
        return MappingProxyType(dict(self._timings))

    def _sample_materials(self, energies):
        values = {}
        for site, key in self.assignments.by_site.items():
            if key not in values:
                optics = self.materials[key].optical_constants
                try:
                    values[key] = optics.at(energies)
                except ValueError as exc:
                    raise ValueError(f"Energies for site {site!r}, material {key}: {exc}") from exc
        return values

    def _sample_factors(self, energies):
        values = self._sample_materials(energies)
        if any(value.ndim == 3 for value in values.values()):
            values = {
                key: value if value.ndim == 3 else value[:, None, None] * np.eye(3)
                for key, value in values.items()
            }
        return np.stack([values[self.assignments.by_site[site]] for site in self.crystal.site_ids], axis=1)

    def validate_all(self, quiet=True):
        """Validate the full current energy, material and geometry plan."""
        prepared = self.prepare()
        if not quiet:
            print(f"Validated {len(prepared.energies)} scans and {len(prepared.q_xyz)} q samples")
        return True

    def prepare(self):
        """Capture immutable inputs and reuse the plan until settings change."""
        if self._prepared is not None:
            return self._prepared
        started = perf_counter()
        energies = frozen(self.Energies)
        angles = frozen(_angles(self.EAngleRotation))
        if self.experiment.hkl is None:
            q_xyz = self.experiment.q_xyz
        else:
            if self.crystal.cell_A is None:
                raise ValueError("experiment.hkl requires crystal.cell_A")
            q_xyz = frozen(reciprocal_vectors(self.crystal.cell_A, self.experiment.hkl))
        factors = frozen(self._sample_factors(energies))
        metadata = {
            "schema_version": 1,
            "package_version": __version__,
            "python_version": platform.python_version(),
            "energy_eV": self.Energies,
            "wavelength_A": wavelength_A(energies).tolist(),
            "EAngleRotation_deg": self.EAngleRotation,
            "k_in": self.beam.k_in.tolist(),
            "incident_jones_real": self.beam.polarization.real.tolist(),
            "incident_jones_imag": self.beam.polarization.imag.tolist(),
            "sample_rotation": self.texture.rotation.tolist(),
            "observable": self.experiment.observable,
            "solver": self.experiment.solver,
            "backend": self.backend_info,
            "backend_options": dict(self.backend_options),
            "convention": "exp(-i omega t); q=k_out-k_in; exp(-i q.r); f1-i*f2",
            "site_ids": self.crystal.site_ids,
            "assignments": {site: int(key) for site, key in self.assignments.by_site.items()},
            "geometry_sha256": _checksum(
                self.crystal.positions_A, self.crystal.occupancy, self.crystal.displacement_A2, q_xyz
            ),
            "response_sha256": _checksum(energies, factors),
            "timings_s": {"prepare": perf_counter() - started},
        }
        self._prepared = PreparedDiffraction(
            self.crystal, self.experiment, self.beam, self.texture, energies, angles, q_xyz, factors,
            self._backend, self.backend_options, json.dumps(metadata, sort_keys=True),
        )
        return self._prepared

    def run(self, return_xarray=True, validate=False):
        """Run the current experiment and publish the result after successful execution."""
        if validate:
            self.validate_all()
        result = self.prepare().run()
        metadata = result.provenance
        if return_xarray:
            started = perf_counter()
            output = result.to_xarray()
            metadata["timings_s"]["host_dataset"] = perf_counter() - started
            metadata_json = json.dumps(metadata, sort_keys=True)
            output.attrs["provenance_json"] = metadata_json
            result = replace(result, _metadata_json=metadata_json)
        else:
            output = result
        self._result = result
        self._timings = metadata["timings_s"]
        return output

    @property
    def scattering_data(self):
        """The most recent successful result for the current configuration."""
        if self._result is None:
            raise RuntimeError("no result for the current configuration; call run()")
        return self._result

    @property
    def simulated(self):
        return self._result is not None

    def scattering_to_xarray(self):
        """Convert the last run to a host Dataset."""
        return self.scattering_data.to_xarray()

    def to_netcdf(self, path):
        """Save the current result with portable complex pairing."""
        write_netcdf(self.scattering_to_xarray(), path)

    def write_run_config(self, path):
        """Save versioned, checksummed metadata for the last successful result."""
        write_run_config(self.scattering_data.provenance, path)

    def release_runtime(self, preserve_cache=True):
        """Detach the current result and optionally discard the prepared host plan."""
        self._result = None
        self._timings = {}
        if not preserve_cache:
            self._prepared = None
