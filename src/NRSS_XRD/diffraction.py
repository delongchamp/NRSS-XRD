"""NRSS-style public lifecycle for direct tensor diffraction experiments."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import platform
from time import perf_counter
from types import MappingProxyType

import numpy as np

from . import __version__
from .assignments import build_from_sidecar, orient_site_factors, read_yaml
from .backends import available_backends, get_backend_info, known_backends, resolve_backend
from .conventions import d_spacing_A, frozen, real_array, reciprocal_vectors, wavelength_A
from .crystal import Crystal, _DerivedProvenance
from .domains import shape_amplitude
from .experiments import Beam, Experiment, Texture
from .optics import OpticalConstants, _it92_coefficients
from .panel_solve import PanelPreparation, prepare_panel, run_panel
from .isolated_lines import prepare_lines
from .powder import PowderPreparation, prepare_powder, run_powder
from .reflections import ReflectionTable
from .qualification import recipe_scope, selected_contraction, stable_digest
from .qualified_recipes import read_workflow_recipe
from ._born_resources import BornResources, allocation_failure
from .results import DiffractionResult, write_netcdf, write_run_config
from .solvers import DirectInputs, build_phase_cache, direct_amplitudes
from .texture import Powder2D
from .tracking import finish_tracking, prepare_tracking, project_tracked
from .tensors import combine_tensors, moment_from_Q, uniaxial_Q

_PHASE_CACHE_VERSION = "direct-phase-v1"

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
    frames: Mapping
    tensor_frames: Mapping

    def __init__(self, by_site, *, frames=None, tensor_frames=None):
        if not isinstance(by_site, Mapping):
            raise TypeError("assignments must map site IDs to material IDs")
        for name, material in by_site.items():
            if not isinstance(name, str) or not name:
                raise ValueError("assignments keys must be nonempty site IDs")
            if isinstance(material, (bool, np.bool_)) or not isinstance(material, (int, np.integer)) or material <= 0:
                raise ValueError(f"assignments[{name!r}] must name a positive material ID")
        oriented = {}
        if frames is not None:
            if not isinstance(frames, Mapping):
                raise ValueError("assignments frames must map site IDs to proper rotations")
            for name, frame in frames.items():
                if name not in by_site:
                    raise ValueError(f"assignments frame refers to unknown site {name!r}")
                try:
                    oriented[name] = Texture.single(frame).rotation
                except ValueError as exc:
                    raise ValueError(f"assignments frame for {name!r} must be a proper rotation") from exc
        basis = {} if tensor_frames is None else dict(tensor_frames)
        for site, name in basis.items():
            if site not in by_site or name not in ("crystal", "local", "specimen", "lab"):
                raise ValueError(f"tensor_frames[{site!r}] must name a known site and crystal, local, specimen or lab")
            if (name == "local") != (site in oriented):
                raise ValueError(f"tensor_frames[{site!r}] must agree with the supplied local orientation")
        object.__setattr__(self, "tensor_frames", MappingProxyType(basis))
        object.__setattr__(self, "by_site", MappingProxyType(dict(by_site)))
        object.__setattr__(self, "frames", MappingProxyType(oriented))

    @classmethod
    def from_file(cls, path):
        """Load a simple stable-site-to-material mapping from safe YAML or JSON."""
        return cls(read_yaml(path))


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
    unexpected = options.keys() - {"precision", "workspace_bytes", "device", "phase_cache", "contraction", "recipe_registry", "population_block"}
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
    cache = options.get("phase_cache", True)
    if not isinstance(cache, bool):
        raise ValueError("backend_options.phase_cache must be a boolean")
    contraction = options.get("contraction", "auto")
    if contraction not in ("auto", "einsum", "matmul"):
        raise ValueError("backend_options.contraction must be 'auto', 'einsum' or 'matmul'")
    population_block = options.get("population_block", 1)
    if type(population_block) is not int or population_block < 1:
        raise ValueError("backend_options.population_block must be a positive integer")
    registry = options.get("recipe_registry")
    if registry is not None:
        registry = str(Path(registry).resolve())
    return MappingProxyType({"precision": precision, "workspace_bytes": workspace, "device": device,
                             "phase_cache": cache, "contraction": contraction, "recipe_registry": registry,
                             "population_block": population_block})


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
    texture: Texture | Powder2D
    energies: np.ndarray
    angles_deg: np.ndarray
    q_xyz: np.ndarray
    factors: np.ndarray
    backend: object
    options: Mapping
    metadata_json: str
    f0_model: tuple[np.ndarray, np.ndarray] | None
    tracking_geometry: Mapping | None
    _phase_cache: object | None
    frame_factors: Mapping
    displacement_A2: np.ndarray
    scalar_groups: tuple | None
    panel_geometry: PanelPreparation | None
    powder_geometry: PowderPreparation | None
    reflections: ReflectionTable | None
    _direct_inputs: DirectInputs | None
    _powder_cache: object | None = None
    _powder_runtime: object | None = None

    def run(self):
        """Execute this captured plan and return a native :class:`DiffractionResult`.

        The result owns its backend arrays. Inspect ``native`` in the selected
        NumPy or CUDA context. Call ``to_xarray()`` to copy device arrays to host
        memory and apply dimension and coordinate labels. A later edit to the
        owning Diffraction object does not change this plan. Solvers preserve
        ordered scan slots, including repeated energies, and expose validity and
        support for the requested observable.
        """
        from .coherence_window import CoherenceDomain

        if self._powder_cache is not None:
            from ._powder_runtime import run_continuous

            return run_continuous(self)[0]
        if isinstance(self.experiment.domain, CoherenceDomain):
            return self._run_coherence()
        if self.panel_geometry is not None:
            return run_panel(self)
        if self.powder_geometry is not None:
            return run_powder(self)
        started = perf_counter()
        backend = self.backend
        xp = backend.xp
        direct = self._direct_inputs
        requested = self.options["roll_method"]
        with backend.context():
            amplitude = direct_amplitudes(
                backend, direct.positions, direct.occupancy, direct.displacement,
                direct.q, direct.factors, self.options["precision"], self.options["workspace_bytes"],
                direct.f0_model, phase_cache=self._phase_cache, scalar_groups=direct.scalar_groups,
                contraction=self.options["contraction"],
            )
            shape = None
            if self.experiment.domain is not None:
                shape = shape_amplitude(xp, direct.q, self.experiment.domain)
                amplitude *= shape if amplitude.ndim == 2 else shape[:, None, None]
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
            tracked_coordinates = {}
            if self.tracking_geometry is not None:
                fixed = {}
                for frame, factors in direct.frame_factors.items():
                    fixed[frame] = direct_amplitudes(
                        backend, direct.positions, direct.occupancy, direct.displacement,
                        direct.q, factors, self.options["precision"], self.options["workspace_bytes"],
                        phase_cache=self._phase_cache, contraction=self.options["contraction"],
                    )
                    if shape is not None:
                        fixed[frame] *= shape[:, None, None]
                    variables[f"F_{frame}"] = (
                        dims + ("cartesian_out", "cartesian_in"), fixed[frame], {"units": "electron"},
                    )
                projected, tracked_coordinates, roll_provenance = self._project_tracked(
                    variables["F_crystal"][1], fixed, requested)
                variables.update(projected)
                finish_tracking(xp, variables, tracked_coordinates, self.energies, self.experiment)
            backend.synchronize()
        paired = self.experiment.friedel_weight is not None
        directions = self.q_xyz.reshape(-1, 2, 3) if paired else self.q_xyz
        q_dims = (dimension, "friedel_sign", "xyz") if paired else (dimension, "xyz")
        coordinates = {
            "scan": np.arange(len(self.energies)),
            "energy_eV": ("scan", self.energies, {"units": "eV"}),
            dimension: np.arange(len(directions)),
            "q_xyz": (q_dims, directions, {"units": "A^-1", "frame": "crystal"}),
            "xyz": ["x", "y", "z"],
            "cartesian_out": ["x", "y", "z"],
            "cartesian_in": ["x", "y", "z"],
            **tracked_coordinates,
        }
        if self.experiment.hkl is not None:
            for axis, index in zip("hkl", self.experiment.hkl.T, strict=True):
                coordinates[axis] = (dimension, index)
            coordinates["d_A"] = (
                dimension, d_spacing_A(self.crystal.cell_A, self.experiment.hkl), {"units": "A"}
            )
        metadata = json.loads(self.metadata_json)
        metadata["timings_s"]["solve"] = perf_counter() - started
        if self.tracking_geometry is not None:
            metadata["born_policy"] = roll_provenance
        return DiffractionResult(variables, coordinates, json.dumps(metadata, sort_keys=True), backend)

    def _project_tracked(self, amplitude, fixed, requested):
        backend = self.backend
        geometry = self.tracking_geometry
        active = int(np.count_nonzero(self.experiment.roll_weights))
        method = requested
        source = "explicit"
        reason = "forced-method"
        resources = BornResources(backend) if backend.name == "cupy" else None
        memory = None
        rays = int(geometry["live"].size)
        fields = geometry["fields"] if geometry["fields"] is not None else geometry["coherencies"]
        size = rays*amplitude.dtype.itemsize*(96 + 16*len(fields))
        required = {"explicit": size, "harmonic": size + rays*amplitude.dtype.itemsize*8*len(fields)}
        # Nine signed evaluations plus the accumulation/guard cost.
        operations = {"explicit": rays*active, "harmonic": rays*(9+3)}

        def check(route):
            nonlocal memory
            if resources is not None:
                memory = resources.read()
                if memory.device < required[route] or memory.host < rays*64:
                    return False
            return True

        if requested == "auto":
            registry = self.options["recipe_registry"]
            if registry is not None:
                method = read_workflow_recipe(
                    registry, self.options["roll_scope"], allowed={"harmonic"},
                    default="explicit", medium=backend, tuning={}, cuda_family="R")
                source = "explicit-registry" if method == "harmonic" else "registry-baseline"
                reason = "resolved-registry"
            elif os.getenv("NRSS_XRD_BORN_AUTO") == "0":
                source, reason, method = "legacy", "legacy-resolver", "explicit"
            elif (resources is not None and self.options["precision"] == "double"
                  and self.experiment.domain is None and operations["harmonic"] < operations["explicit"]):
                method = "harmonic"
                source, reason = "portable", "lower-predicted-work"
            else:
                method = "explicit"
                source, reason = "portable", "short-or-unsupported-roll"
        if active <= 9 and method == "harmonic":
            method, reason = "explicit", "nine-node-shortcut"

        selected = method
        if not check(method):
            if requested != "auto" or method != "harmonic" or not check("explicit"):
                raise MemoryError(f"tracked Born {method} exceeds live memory headroom")
            method, reason = "explicit", "live-headroom-reselection"

        guard_used = False

        def admit_explicit():
            nonlocal guard_used
            guard_used = True
            if not check("explicit"):
                raise MemoryError("tracked Born explicit fallback exceeds live memory headroom")

        def evaluate(route):
            return project_tracked(backend, amplitude, geometry, self.experiment, self.angles_deg,
                                   specimen=fixed.get("specimen"), laboratory=fixed.get("lab"),
                                   roll_method=route, admit_explicit=admit_explicit)

        history = []
        try:
            projected, coordinates = evaluate(method)
        except (MemoryError, RuntimeError) as error:
            if (guard_used or requested != "auto" or method != "harmonic"
                    or not allocation_failure(backend, error)):
                raise
            failure = f"{type(error).__name__}: {str(error)[:200]}"
        else:
            failure = None
        if failure is not None:
            admit_explicit()
            projected, coordinates = evaluate("explicit")
            history.append(dict(method=method, error=failure, fallback="explicit"))
            reason = "allocation-fallback"
        actual = coordinates["roll_method_used"][1]
        if failure is None and method != actual:
            reason = "harmonic-cancellation-guard"
        provenance = dict(policy="portable-born-v1", backend=backend.name, device=backend.device,
                          requested=requested, selected=selected, executed=actual, algorithm=actual,
                          source=source, reason=reason, active_rolls=active,
                          operations=operations, device_bytes=required if resources is not None else None,
                          memory=asdict(memory) if memory is not None else None,
                          retry=bool(history), retry_history=history)
        return projected, coordinates, provenance

    def _run_coherence(self):
        started = perf_counter()
        domain = self.experiment.domain
        backend = self.backend
        xp = backend.xp
        q = self.q_xyz
        norm_q_square = (q*q).sum(axis=1)/(4*np.pi)**2
        damping = np.exp(-.5*np.einsum("qi,nij,qj->qn", q, self.displacement_A2, q, optimize=True))
        damping *= self.crystal.occupancy
        scalar = self.factors.ndim == 2
        identity = 1. if scalar else np.eye(3)
        f0 = None
        if self.f0_model is not None:
            coefficients, offsets = self.f0_model
            decay = np.exp(-norm_q_square[:, None, None]*coefficients[None, :, 4:8])
            f0 = (decay*coefficients[None, :, :4]).sum(axis=2)+offsets
        means, by_cell, by_window, diagnostics = [], [], [], []
        with backend.context():
            for factor in self.factors:
                if scalar:
                    tensor = factor[None]
                    if f0 is not None:
                        tensor = tensor+f0
                    tensor = tensor*damping
                else:
                    tensor = factor[None]
                    if f0 is not None:
                        tensor = tensor+f0[..., None, None]*identity
                    tensor = tensor*damping[..., None, None]
                answer = domain.born(self.crystal.cell_A, self.crystal.fractional, q, tensor,
                                     backend=backend.name, device=backend.device,
                                     workspace_bytes=self.options["workspace_bytes"],
                                     recipe_registry=self.options["recipe_registry"])
                by_cell.append(answer.per_cell)
                diagnostics.append(answer.diagnostics)
                if answer.per_window is not None:
                    means.append(answer.mean_amplitude)
                    by_window.append(answer.per_window)
            cell = xp.stack(by_cell)
            dimension = "ray" if self.experiment.hkl is None else "reflection"
            dims = ("scan", dimension)
            gram_dims = (*dims, "response_channel", "response_channel_conjugated")
            units = {"units": "electron^2", "normalization": answer.diagnostics["normalization"]}
            variables = {
                "C_window_per_cell": (gram_dims, cell, units),
                "valid": (dims, xp.ones(cell.shape[:2], dtype=bool), {}),
                "support": (dims, xp.ones(cell.shape[:2], dtype=bool), {}),
            }
            if scalar:
                variables["I_raw"] = (dims, cell[..., 0, 0].real, units)
            if by_window:
                variables["C_window_per_window"] = (gram_dims, xp.stack(by_window), {"units": "electron^2"})
                variables["F_window_mean"] = (
                    (*dims, "response_channel"), xp.stack(means), {"units": "electron"},
                )
            backend.synchronize()
        channels = ["scalar"] if scalar else [a+b for a in "xyz" for b in "xyz"]
        coords = {
            "scan": np.arange(len(self.energies)), "energy_eV": ("scan", self.energies, {"units": "eV"}),
            dimension: np.arange(len(q)), "xyz": list("xyz"),
            "q_xyz": ((dimension, "xyz"), q, {"units": "A^-1", "frame": "crystal"}),
            "response_channel": channels, "response_channel_conjugated": channels,
        }
        if self.experiment.hkl is not None:
            for axis, index in zip("hkl", self.experiment.hkl.T, strict=True):
                coords[axis] = (dimension, index)
            coords["d_A"] = (dimension, d_spacing_A(self.crystal.cell_A, self.experiment.hkl), {"units": "A"})
        metadata = json.loads(self.metadata_json)
        metadata["coherence"] = diagnostics
        metadata["timings_s"]["solve"] = perf_counter()-started
        return DiffractionResult(variables, coords, json.dumps(metadata, sort_keys=True), backend)


class Diffraction:
    """Own an immutable sample, run settings and the last successful result."""

    def __init__(
        self, crystal, materials, assignments, config, *, experiment, beam=None, texture=None,
        backend="numpy", backend_options=None, numMaterial=None,
    ):
        self._prepared = None
        self._result = None
        self._timings = {}
        self._cached_geometry = None
        self._powder_cache = None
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

    @classmethod
    def from_files(cls, assignments, *, config, experiment, **kwargs):
        """Resolve a versioned sidecar and construct the same in-memory simulation."""
        crystal, materials, site_map = build_from_sidecar(assignments)
        return cls(crystal, materials, site_map, config, experiment=experiment, **kwargs)

    def _invalidate(self):
        self._prepared = None
        self._result = None
        self._timings = {}

    @property
    def crystal(self):
        """Current immutable site geometry in Å. Assignment checks precede replacement."""
        return self._crystal

    @crystal.setter
    def crystal(self, value):
        if not isinstance(value, Crystal):
            raise TypeError("crystal must be a Crystal")
        if hasattr(self, "_assignments"):
            self._validate_sites(value, self._assignments, self._materials)
        if hasattr(self, "_experiment") and self.experiment.hkl is not None and value.cell_A is None:
            raise ValueError("experiment.hkl requires crystal.cell_A")
        self._crystal = value
        self._invalidate()

    @property
    def experiment(self):
        """Current observable and geometry request. Replacement invalidates the prepared run."""
        return self._experiment

    @experiment.setter
    def experiment(self, value):
        if not isinstance(value, Experiment):
            raise TypeError("experiment must be an Experiment")
        if value.hkl is not None and self.crystal.cell_A is None:
            raise ValueError("experiment.hkl requires crystal.cell_A")
        self._experiment = value
        self._invalidate()

    @property
    def beam(self):
        """Current lab-frame incident direction and polarization state or states."""
        return self._beam

    @beam.setter
    def beam(self, value):
        if not isinstance(value, Beam):
            raise TypeError("beam must be a Beam")
        self._beam = value
        self._invalidate()

    @property
    def texture(self):
        """Current independent crystal orientations and their population weights."""
        return self._texture

    @texture.setter
    def texture(self, value):
        if not isinstance(value, (Texture, Powder2D)):
            raise TypeError("texture must be a Texture or Powder2D")
        self._texture = value
        self._invalidate()

    @property
    def materials(self):
        """Read-only material registry, keyed by material ID. Use ``update_material`` to edit it."""
        return self._materials

    @property
    def numMaterial(self):
        """Number of entries in the material registry."""
        return len(self._materials)

    @property
    def assignments(self):
        """Current site-to-material bindings and tensor-frame definitions."""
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
            if materials[material].optical_constants.scope == "bulk":
                raise ValueError(f"assignments[{name!r}] cannot use a bulk optical response")

    @property
    def config(self):
        """A copy of the current configuration, including ordered energies in eV and field angles."""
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
        """Requested array backend. Continuous spin also permits ``auto``."""
        return self._backend_requested

    @backend.setter
    def backend(self, value):
        if value == "auto" and not isinstance(self.texture, Powder2D):
            raise ValueError("backend='auto' is available for continuous specimen spin")
        selected = resolve_backend("numpy") if value == "auto" else resolve_backend(value, self.backend_options["device"])
        self._backend_requested = value
        self._backend = selected
        self._invalidate()

    @property
    def backend_options(self):
        """Read-only backend settings for precision, device, workspace and solver selection."""
        return self._backend_options

    @backend_options.setter
    def backend_options(self, value):
        options = _options(value)
        selected = resolve_backend("numpy") if self.backend == "auto" else resolve_backend(self.backend, options["device"])
        self._backend_options = options
        self._backend = selected
        self._invalidate()

    @property
    def backend_info(self):
        """Execution backend, device and precision metadata."""
        if self._result is not None and isinstance(self.texture, Powder2D):
            return self._result.provenance["backend"]
        return get_backend_info(self._backend.name, device=self._backend.device)

    @property
    def backend_timings(self):
        """Timing measurements in seconds from the last successful run."""
        return MappingProxyType(dict(self._timings))

    def update_material(self, material):
        """Atomically replace one registered material while retaining site assignments."""
        if not isinstance(material, Material) or material.materialID not in self.materials:
            raise ValueError("material must be a Material with an existing materialID")
        registry = MappingProxyType(dict(self.materials) | {material.materialID: material})
        self._validate_sites(self.crystal, self.assignments, registry)
        self._sample_factors(self.Energies, registry=registry)
        self._materials = registry
        self._invalidate()

    def update_Q(self, materialID, *, Q, weight, isotropic, coefficient):
        """Replace one material with an explicit weighted Q tensor response."""
        if materialID not in self.materials:
            raise ValueError(f"unknown materialID {materialID!r}")
        original = self.materials[materialID]
        optics = original.optical_constants
        tensor = combine_tensors(isotropic, np.asarray(coefficient)[..., None], [moment_from_Q(Q, weight)])
        updated = OpticalConstants(
            optics.energy_eV, tensor, kind=optics.kind, scope=optics.scope, quantity=optics.quantity,
            intervals_eV=optics.intervals_eV, valid_nodes=optics.valid_nodes,
            energy_offset_eV=optics.energy_offset_eV,
            metadata=optics.metadata | {"representation": "symmetric", "orientation": "explicit weighted Q"},
        )
        self.update_material(Material(original.materialID, original.name, updated))

    def update_S(self, materialID, *, S, axis, weight, isotropic, coefficient):
        """Replace a material response with a declared uniaxial second moment."""
        self.update_Q(
            materialID, Q=uniaxial_Q(axis, S), weight=weight, isotropic=isotropic, coefficient=coefficient,
        )

    def _sample_materials(self, energies, registry=None):
        values = {}
        registry = self.materials if registry is None else registry
        for site, key in self.assignments.by_site.items():
            if key not in values:
                optics = registry[key].optical_constants
                if optics.scope == "bulk":
                    raise ValueError(f"assignments[{site!r}] cannot use a bulk optical response")
                try:
                    values[key] = optics.at(energies)
                except ValueError as exc:
                    raise ValueError(f"Energies for site {site!r}, material {key}: {exc}") from exc
        return values

    def _sample_factors(self, energies, *, registry=None):
        values = self._sample_materials(energies, registry=registry)
        return orient_site_factors(self.crystal, self.assignments, values)

    def _f0_model(self):
        mode = self.experiment.f0_mode
        if mode == "as_tabulated":
            return None
        table = np.zeros((len(self.crystal.site_ids), 9))
        offsets = np.zeros(len(table))
        elements = {}
        for index, (site, element) in enumerate(zip(self.crystal.site_ids, self.crystal.elements, strict=True)):
            optics = self.materials[self.assignments.by_site[site]].optical_constants
            kind = optics.kind
            if kind == "custom" or (kind == "forward_total" and mode == "forward"):
                continue
            if element not in elements:
                try:
                    elements[element] = _it92_coefficients(element)
                except ValueError as exc:
                    raise ValueError(f"f0 for site {site!r}: {exc}") from exc
            coeff = elements[element]
            if mode == "forward":
                offsets[index] = coeff[:4].sum() + coeff[8]
            else:
                table[index] = coeff
                offsets[index] = coeff[8] if kind == "anomalous_correction" else -coeff[:4].sum()
        if not np.any(table) and not np.any(offsets):
            return None
        return frozen(table), frozen(offsets)

    def validate_all(self, quiet=True):
        """Validate the full current energy, material and geometry plan."""
        prepared = self.prepare()
        if not quiet:
            print(f"Validated {len(prepared.energies)} scans and reciprocal shape {prepared.q_xyz.shape[:-1]}")
        return True

    def _prepare_geometry(self, energies, angles):
        panel_geometry = None
        powder_geometry = None
        if self.experiment.observable == "fixed_panel":
            panel_geometry = prepare_panel(self.experiment, self.beam, energies, angles)
            q_xyz = panel_geometry.coords["q_lab_xyz"][1]
        elif self.experiment.observable == "powder":
            powder_geometry = prepare_powder(self.experiment, self.beam, energies, angles)
            q_xyz = powder_geometry.q_lab_Ainv
        elif self.experiment.hkl is None:
            q_xyz = self.experiment.q_xyz
        else:
            if self.crystal.cell_A is None:
                raise ValueError("experiment.hkl requires crystal.cell_A")
            q_xyz = frozen(reciprocal_vectors(self.crystal.cell_A, self.experiment.signed_hkl))
        return q_xyz, panel_geometry, powder_geometry

    def _run_metadata(self, started, energies, tracking_geometry, f0_model, contraction, scope, roll_scope,
                      geometry_digest, response_digest, phase_cached, reused_phase, scalar_groups):
        polarization = self.beam.polarization
        domain = self.experiment.domain
        cif = self.crystal._cif_provenance
        texture = self.texture
        continuous_spin = isinstance(texture, Powder2D)
        outer = texture.base if continuous_spin else texture
        metadata = {
            "schema_version": 1,
            "package_version": __version__,
            "python_version": platform.python_version(),
            "energy_eV": self.Energies,
            "wavelength_A": wavelength_A(energies).tolist(),
            "EAngleRotation_deg": self.EAngleRotation,
            "k_in": self.beam.k_in.tolist(),
            "incident_jones_real": None if polarization is None else polarization.real.tolist(),
            "incident_jones_imag": None if polarization is None else polarization.imag.tolist(),
            "jones_handedness": "exp(-i omega t); outgoing axes are given by analyzer_basis_xyz",
            "plane_direction": None if tracking_geometry is None else tracking_geometry["plane"].tolist(),
            "sample_rotation": outer.rotations[0].tolist() if not continuous_spin and len(outer.rotations) == 1 else None,
            "texture_probability_coverage": outer.coverage,
            "texture_sha256": _checksum(outer.rotations, outer.weights, outer.valid,
                                        *((texture.axis,) if continuous_spin else ())),
            "specimen_rotation": None if self.experiment.specimen_rotation is None else self.experiment.specimen_rotation.tolist(),
            "domain": None if domain is None else domain.provenance(),
            "roll_angles_deg": None if self.experiment.roll_angles_deg is None else self.experiment.roll_angles_deg.tolist(),
            "roll_weights": None if self.experiment.roll_weights is None else self.experiment.roll_weights.tolist(),
            "observable": self.experiment.observable,
            "solver": self.experiment.solver,
            "f0_mode": self.experiment.f0_mode,
            "apply_displacements": bool(self.experiment.apply_displacements),
            "f0_table": None if f0_model is None else "Gemmi IT92 neutral atoms",
            "structure_source_sha256": None if cif is None else cif.source_sha256,
            "backend": self.backend_info,
            "backend_options": dict(self.backend_options),
            "contraction_selected": contraction,
            "recipe_scope": scope,
            "roll_recipe_scope": roll_scope,
            "convention": "exp(-i omega t); q=k_out-k_in; exp(-i q.r); f1-i*f2",
            "site_ids": self.crystal.site_ids,
            "assignments": {site: int(key) for site, key in self.assignments.by_site.items()},
            "site_frames": {site: frame.tolist() for site, frame in self.assignments.frames.items()},
            "tensor_frames": dict(self.assignments.tensor_frames),
            "optics_sources": {
                str(key): material.optical_constants.metadata.get("response", material.name)
                for key, material in self.materials.items()
            },
            "geometry_sha256": geometry_digest,
            "phase_cache": {"algorithm": _PHASE_CACHE_VERSION, "cached": phase_cached, "reused": phase_cached and reused_phase},
            "scalar_material_groups": None if scalar_groups is None else len(scalar_groups),
            "response_sha256": response_digest,
            "timings_s": {"prepare": perf_counter() - started},
        }
        if continuous_spin:
            metadata["powder_2d"] = {
                "axis": texture.axis.tolist(), "requested_method": texture.method,
                "requested_backend": self.backend, "rtol": texture.rtol, "atol": texture.atol,
                "outer_poses": len(outer.rotations), "outer_input_weight_sum": outer.input_weight_sum,
            }
        source = self.crystal.provenance
        if isinstance(source, _DerivedProvenance):
            metadata["structure_transformations"] = [
                {"name": step.name, "groups": step.groups} for step in source.transformations
            ]
        if tracking_geometry is not None:
            weight = self.experiment.friedel_weight
            metadata["friedel"] = {
                "mode": "signed" if weight is None else "paired",
                "weight": weight, "hkl": self.experiment.hkl.tolist(),
                "roll_zero_uvw": self.experiment.roll_zero_uvw.tolist(),
            }
        return metadata

    def prepare(self):
        """Capture immutable inputs and reuse the plan until settings change."""
        from .coherence_window import CoherenceDomain

        if self._prepared is not None:
            return self._prepared
        started = perf_counter()
        continuous_spin = isinstance(self.texture, Powder2D)
        if continuous_spin:
            from ._powder_runtime import PowderCache, check_continuous_request

            check_continuous_request(self)
            if self._powder_cache is None:
                self._powder_cache = PowderCache()
        elif self.backend == "auto":
            raise ValueError("backend='auto' requires a continuous texture")
        energies = frozen(self.Energies)
        angles = frozen(_angles(self.EAngleRotation))
        q_xyz, panel_geometry, powder_geometry = self._prepare_geometry(energies, angles)
        reflections = None if self.experiment.lines is None else prepare_lines(
            self.crystal, self.experiment, q_xyz, energies,
        )
        factors, frame_factors = self._sample_factors(energies)
        factors = frozen(factors)
        if frame_factors and self.experiment.observable not in ("track_bragg", "fixed_panel", "powder"):
            raise ValueError("specimen and lab tensor assignments require a laboratory observable")
        frame_factors = MappingProxyType({key: frozen(value) for key, value in frame_factors.items()})
        f0_model = self._f0_model()
        scalar_groups = None
        if factors.ndim == 2:
            by_material = {}
            for index, site in enumerate(self.crystal.site_ids):
                by_material.setdefault(self.assignments.by_site[site], []).append(index)
            if len(by_material) < len(self.crystal.site_ids):
                scalar_groups = tuple(tuple(group) for group in by_material.values())
        tracking_geometry = None
        if self.experiment.observable == "track_bragg":
            geometry = prepare_tracking(
                self.crystal, q_xyz, energies, self.experiment, self.beam, self.texture, angles,
            )
            tracking_geometry = MappingProxyType({
                name: MappingProxyType(value) if name == "analyzer_attrs" else None if value is None else frozen(value)
                for name, value in geometry.items()
            })
        displacement = self.crystal.displacement_A2
        if not self.experiment.apply_displacements:
            displacement = frozen(np.zeros_like(displacement))
        fixed_lab = panel_geometry is not None or powder_geometry is not None
        direct = None if continuous_spin else DirectInputs.prepare(
            self._backend, self.backend_options["precision"], self.crystal, displacement,
            None if fixed_lab else q_xyz, factors, frame_factors, f0_model, scalar_groups,
        )
        geometry_digest = _checksum(
            self.crystal.positions_A, self.crystal.occupancy, displacement, q_xyz,
        )
        response_digest = _checksum(energies, factors, *frame_factors.values(), *(() if f0_model is None else f0_model))
        workspace = self.backend_options
        is_coherence = isinstance(self.experiment.domain, CoherenceDomain)
        if is_coherence:
            if self.crystal.cell_A is None:
                raise ValueError("a statistical domain requires a periodic crystal cell")
            if workspace["precision"] != "double":
                raise ValueError("statistical domain calculations require double precision")
        contraction = workspace["contraction"]
        registry = workspace["recipe_registry"]
        scope = None
        if (registry is not None and self.experiment.observable == "at_q" and
                factors.ndim == 4 and self.experiment.domain is None):
            boundary = {
                "phase": geometry_digest, "texture": _checksum(self.texture.rotation),
                "beam": _checksum(self.beam.k_in, angles, *(v for v in (self.beam.fields(angles), self.beam.coherencies)
                                                            if v is not None)),
                "frames": [(name, _checksum(matrix)) for name, matrix in self.assignments.frames.items()],
                "tensor_frames": dict(self.assignments.tensor_frames),
            }
            scope = recipe_scope(self.backend, workspace, self.experiment.observable, stable_digest(boundary), response_digest)
        if contraction == "auto":
            contraction = "einsum" if scope is None else selected_contraction(registry, scope)
        roll_method = self.experiment.roll_method
        roll_scope = None
        if tracking_geometry is not None and registry is not None:
            domain = self.experiment.domain
            fixed_geometry = {
                "lattice": geometry_digest,
                "rays": _checksum(tracking_geometry["k_out"], tracking_geometry["pose"],
                                  tracking_geometry["roll_basis"], tracking_geometry["outgoing"],
                                  tracking_geometry["live"]),
                "angles": _checksum(angles, self.experiment.roll_angles_deg, self.experiment.roll_weights),
                "polarization": _checksum(*(tracking_geometry[k] for k in ("fields", "coherencies")
                                             if tracking_geometry[k] is not None)),
                "friedel_weight": self.experiment.friedel_weight,
                "analyzer_transmission": self.experiment.analyzer_weights.tolist(),
                "domain": None if domain is None else _checksum(domain.repeats, domain.repeat_vectors_A, domain.origin_A),
                "contraction": contraction,
            }
            roll_scope = recipe_scope(self.backend, workspace, "tracked_roll", stable_digest(fixed_geometry), response_digest)
        execution_options = MappingProxyType(dict(workspace) | {
            "contraction": contraction, "roll_method": roll_method, "roll_scope": roll_scope,
            "population_block": self.backend_options["population_block"],
        })
        key = (
            _PHASE_CACHE_VERSION, self.backend, self._backend.device, self.backend_options["precision"],
            self.backend_options["workspace_bytes"], self.backend_options["phase_cache"], geometry_digest,
        )
        reused_phase = not fixed_lab and self._cached_geometry is not None and self._cached_geometry[0] == key
        if fixed_lab or is_coherence:
            phases = None
        elif reused_phase:
            phases = self._cached_geometry[1]
        elif self.backend_options["phase_cache"]:
            phases = build_phase_cache(
                self._backend, direct.positions, direct.occupancy, direct.displacement,
                direct.q, self.backend_options["precision"], self.backend_options["workspace_bytes"],
            )
            self._cached_geometry = key, phases
        else:
            phases = None
        metadata = self._run_metadata(
            started, energies, tracking_geometry, f0_model, contraction, scope, roll_scope,
            geometry_digest, response_digest, phases is not None, reused_phase, scalar_groups,
        )
        self._prepared = PreparedDiffraction(
            self.crystal, self.experiment, self.beam, self.texture, energies, angles, q_xyz, factors,
            self._backend, execution_options, json.dumps(metadata, sort_keys=True), f0_model, tracking_geometry, phases,
            frame_factors, displacement, scalar_groups, panel_geometry, powder_geometry, reflections, direct,
            self._powder_cache if continuous_spin else None,
        )
        return self._prepared

    def run(self, return_xarray=True, validate=False):
        """Evaluate the current configuration and retain its last successful result.

        By default, return a host xarray Dataset with one ordered ``scan`` slot per
        requested energy, including duplicates. Geometry supplies the remaining
        dimensions: ``ray``, ``reflection``, detector ``v/u`` or powder bins.
        Fixed fields and analyzed outputs add ``incident`` and ``analyzer`` axes
        when applicable. Unsupported observations retain their masks and NaNs.

        With ``return_xarray=False``, keep the arrays native in a
        :class:`DiffractionResult` and convert explicitly with ``to_xarray()``.
        ``validate=True`` runs validation before execution. Configuration edits
        invalidate the last result and the captured plan. A previously obtained
        plan remains usable. Use ``release_runtime()`` to detach cached results.
        """
        if validate:
            self.validate_all()
        prepared = self.prepare()
        if prepared._powder_cache is not None:
            from ._powder_runtime import run_continuous

            result, output = run_continuous(prepared, publish=return_xarray)
            metadata = result.provenance
        elif return_xarray:
            result = prepared.run()
            metadata = result.provenance
            started = perf_counter()
            output = result.to_xarray()
            metadata["timings_s"]["host_dataset"] = perf_counter() - started
            metadata_json = json.dumps(metadata, sort_keys=True)
            output.attrs["provenance_json"] = metadata_json
            result = replace(result, _metadata_json=metadata_json)
        else:
            result = output = prepared.run()
            metadata = result.provenance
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
        """Whether the current configuration has a retained diffraction result."""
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
        """Detach the result, release cached device references and optionally clear the CPU plan."""
        self._result = None
        self._timings = {}
        if self._powder_cache is not None and (not preserve_cache or self.backend != "numpy"):
            self._powder_cache.clear()
        if not preserve_cache or self._backend.device is not None:
            self._prepared = None
            self._cached_geometry = None
