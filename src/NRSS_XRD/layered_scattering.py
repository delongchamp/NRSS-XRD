"""Reciprocal exit fields, coherent site sums and independent depth probes."""

from collections import Counter
from dataclasses import dataclass, field, fields
from itertools import product
from math import fsum

import numpy as np

from ._identity import array_identity as _array_identity
from .coherence_window import CoherenceDomain, CoherenceMoments, UnsupportedCoherenceModelError, box_moments
from .conventions import complex_expm1 as _complex_expm1, frozen, real_array, unit_vector, wavelength_A
from .crystal import Crystal
from .cuda_memory import working_space
from .domains import FiniteDomain, shape_amplitude
from .ensemble import probabilities
from .layers import LayerStack
from .optics import atomic_f0
from .polarization import analyzer_reference, coherency_matrices, outgoing_analyzers, polarization_vectors, surface_azimuth
from .qualification import LAYERED_REGISTRY_FORMAT, recipe_scope, selected_layered_recipe, stable_digest
from .results import DiffractionResult
from .sp2_dispatch import array_identity, physical_layered, workflow_call
from .texture import Texture


@dataclass(frozen=True, slots=True, eq=False, init=False)
class UniformCell:
    """A volume-normalized parallelepiped in the region's local Cartesian frame.

    `edges_A` has three edge vectors as columns. `center_A` is measured
    from the same local origin as the sites. Both rotate with the region.
    Declare the optical layer's mean independently in its permittivity.
    """

    edges_A: np.ndarray
    center_A: np.ndarray

    def __init__(self, edges_A, *, center_A):
        edges = real_array(edges_A, "uniform cell edges_A")
        center = real_array(center_A, "uniform cell center_A")
        if edges.shape != (3, 3) or center.shape != (3,):
            raise ValueError("uniform cell needs three Cartesian edge columns and a Cartesian center")
        scale = abs(edges).max()
        if not scale or np.linalg.matrix_rank(edges / scale) != 3:
            raise ValueError("uniform cell edges must span a volume")
        object.__setattr__(self, "edges_A", frozen(edges))
        object.__setattr__(self, "center_A", frozen(center))

    def _identity(self):
        return ("uniform-cell-v1", _array_identity(self.edges_A), _array_identity(self.center_A))


@dataclass(frozen=True, slots=True, eq=False, init=False)
class ScatteringRegion:
    """Explicit coherent sites in one host layer, with pre-subtracted electron contrast.

    ``origin_A`` is in laboratory XYZ. Positions and contrast tensors are in
    local Cartesian coordinates and can be placed by a proper rotation.
    Each response is a scalar or complex symmetric tensor in reduced electron
    units. For discrete contrasts the input must already exclude the optical
    mean. With `uniform_cell`, input the physical site factors and this
    solver subtracts their occupied mean uniformly inside each cell. Set
    the host's optical permittivity independently. Elastic terms are element-to-site weights multiplying
    ``f0(|q|) - f0(elastic_reference_Ainv)`` in the isotropic tensor component.
    """

    layer: str
    _positions: np.ndarray = field(repr=False)
    _offsets: np.ndarray = field(repr=False)
    _contrast: np.ndarray = field(repr=False)
    _occupancy: np.ndarray = field(repr=False)
    _elastic_terms: tuple = field(repr=False)
    _elastic_reference: float | None
    _isotropic: np.ndarray = field(repr=False)
    origin_A: np.ndarray
    rotation: np.ndarray
    crystal: Crystal | None
    domain: FiniteDomain | CoherenceDomain | None
    motif_contrast: np.ndarray | None
    uniform_cell: UniformCell | None
    window_reference: str | None

    def __init__(self, layer, positions_A, contrast, *, origin_A=(0, 0, 0), rotation=None, occupancy=None,
                 elastic_terms=None, elastic_reference_Ainv=None, uniform_cell=None):
        if uniform_cell is not None and not isinstance(uniform_cell, UniformCell):
            raise TypeError("uniform_cell must be a UniformCell")
        if not isinstance(layer, str) or not layer:
            raise ValueError("layer must name the optical host")
        p = real_array(positions_A, "positions_A")
        origin = real_array(origin_A, "origin_A")
        if p.ndim != 2 or p.shape[1] != 3 or not len(p) or origin.shape != (3,):
            raise ValueError("positions_A and origin_A need Cartesian coordinates")
        weights = np.ones(len(p)) if occupancy is None else real_array(occupancy, "occupancy")
        if weights.shape != (len(p),) or np.any((weights < 0) | (weights > 1)):
            raise ValueError("occupancy must give one value from 0 to 1 per site")
        f = np.asarray(contrast)
        if f.dtype.kind not in "fiuc" or not np.all(np.isfinite(f)) or f.shape not in ((len(p),), (len(p), 3, 3)):
            raise ValueError("contrast must give finite scalar or tensor factors for each site")
        if f.ndim == 1:
            f = f[:, None, None] * np.eye(3)
        if not np.allclose(f, f.swapaxes(-1, -2), rtol=0, atol=1e-13):
            raise ValueError("site contrast tensors must be symmetric")
        isotropic = (f == f[:, :1, :1]*np.eye(3)).all(axis=(1, 2))
        terms = tuple((key, frozen(real_array(value, "elastic term"))) for key, value in (elastic_terms or {}).items())
        reference = None
        if terms:
            if any(value.shape != (len(p),) for _, value in terms):
                raise ValueError("each elastic term needs one weight per site")
            reference_array = real_array(elastic_reference_Ainv, "elastic_reference_Ainv")
            if reference_array.ndim or reference_array < 0:
                raise ValueError("elastic reference momentum must be a nonnegative scalar")
            reference = float(reference_array)
            for element, _ in terms:
                atomic_f0(element, reference)
        pose = Texture.single(rotation).rotation
        offsets = frozen(p @ pose.T)
        object.__setattr__(self, "_offsets", offsets)
        object.__setattr__(self, "_positions", frozen(offsets + origin))
        rotated = np.asarray(pose @ f @ pose.T, dtype=np.complex128)
        rotated[isotropic] = f[isotropic]
        object.__setattr__(self, "_contrast", frozen(rotated))
        object.__setattr__(self, "_isotropic", frozen(isotropic))
        object.__setattr__(self, "_occupancy", frozen(weights))
        object.__setattr__(self, "_elastic_terms", terms)
        object.__setattr__(self, "_elastic_reference", reference)
        object.__setattr__(self, "layer", layer)
        object.__setattr__(self, "origin_A", frozen(origin))
        object.__setattr__(self, "rotation", frozen(pose))
        object.__setattr__(self, "crystal", None)
        object.__setattr__(self, "domain", None)
        object.__setattr__(self, "motif_contrast", None)
        object.__setattr__(self, "uniform_cell", uniform_cell)
        object.__setattr__(self, "window_reference", None)

    @classmethod
    def from_crystal(cls, layer, crystal, contrast, *, domain=None, origin_A=(0, 0, 0), rotation=None,
                     elastic_terms=None, elastic_reference_Ainv=None, uniform_cell=None, window_reference=None):
        """Place a motif and any finite repeats as one coherent object in a layer.

        The domain origin and repeat vectors rotate with the crystal. Each
        motif contrast and elastic basis use the Crystal site order.
        For a CoherenceDomain, origin_A specifies the fixed box center.
        Set window_reference to 'uniform' for a signed mean-density reference.
        """
        if not isinstance(crystal, Crystal):
            raise TypeError("crystal must be a Crystal")
        if np.any(crystal.displacement_A2):
            raise ValueError("static DWBA regions require an explicit atomic motion model for nonzero displacement")
        factors = np.asarray(contrast)
        if domain is not None and not isinstance(domain, (FiniteDomain, CoherenceDomain)):
            raise TypeError("domain must be a FiniteDomain or CoherenceDomain")
        if isinstance(domain, CoherenceDomain):
            if crystal.cell_A is None:
                raise ValueError("a statistical domain requires a periodic crystal cell")
            if domain.envelope != "box":
                raise UnsupportedCoherenceModelError("a smooth bulk correlation needs finite layer support")
            if uniform_cell is not None or window_reference not in (None, "uniform"):
                raise ValueError("use window_reference='uniform' for a fixed box reference")
        elif window_reference is not None:
            raise ValueError("window_reference requires a CoherenceDomain")
        region = cls(layer, crystal.positions_A, factors, origin_A=origin_A,
                     rotation=rotation, occupancy=crystal.occupancy, elastic_terms=elastic_terms,
                     elastic_reference_Ainv=elastic_reference_Ainv, uniform_cell=uniform_cell)
        object.__setattr__(region, "crystal", crystal)
        object.__setattr__(region, "domain", domain)
        object.__setattr__(region, "motif_contrast", frozen(factors))
        object.__setattr__(region, "window_reference", window_reference)
        return region

    def _response_terms(self, transfer_Ainv):
        if not self._elastic_terms:
            yield self, None
            return
        terms = [(self._contrast, self.motif_contrast, None)]
        for element, weight in self._elastic_terms:
            coefficient = atomic_f0(element, transfer_Ainv) - atomic_f0(element, self._elastic_reference)
            tensor = frozen(weight[:, None, None] * np.eye(3, dtype=np.complex128))
            terms.append((tensor, weight if self.crystal is not None else None, coefficient))
        for tensor, motif, coefficient in terms:
            term = object.__new__(type(self))
            for entry in fields(self):
                object.__setattr__(term, entry.name, getattr(self, entry.name))
            object.__setattr__(term, "_contrast", tensor)
            if coefficient is not None:
                object.__setattr__(term, "_isotropic", frozen(np.ones(len(tensor), bool)))
            object.__setattr__(term, "motif_contrast", motif)
            object.__setattr__(term, "_elastic_terms", ())
            object.__setattr__(term, "_elastic_reference", None)
            yield term, coefficient

    @property
    def motif_size(self):
        """Number of resident sites."""
        return len(self._positions)

    @property
    def site_count(self):
        """Logical site count after all copies."""
        if isinstance(self.domain, CoherenceDomain):
            raise UnsupportedCoherenceModelError("a statistical box has a variable realization site count")
        return self.motif_size * (1 if self.domain is None else self.domain.copies)

    def _resolved_window(self):
        return self.domain.resolve(self.crystal.cell_A, center_A=self.origin_A, rotation=self.rotation)

    def _geometry(self):
        if isinstance(self.domain, CoherenceDomain):
            return self._resolved_window().vertices_A, np.eye(3), (1, 1, 1)
        if self.domain is None:
            return self._positions, np.eye(3), (1, 1, 1)
        return (
            self._positions + self.domain.origin_A @ self.rotation.T,
            self.rotation @ self.domain.repeat_vectors_A, tuple(map(int, self.domain.repeats)),
        )

    def _cell_geometry(self, stack):
        cell = self.uniform_cell
        positions, vectors, counts = self._geometry()
        shift = 0. if self.domain is None else self.rotation @ self.domain.origin_A
        local_center = self.rotation @ cell.center_A
        center = self.origin_A + shift + local_center
        edges = self.rotation @ cell.edges_A
        offsets = self._offsets - local_center
        extent = abs(edges[2]).sum() / 2
        ends = -vectors[2] * (np.asarray(counts, dtype=float) - 1)
        near = min(-positions[:, 2].max(), -center[2] - extent) + np.minimum(ends, 0).sum()
        far = max(-positions[:, 2].min(), -center[2] + extent) + np.maximum(ends, 0).sum()
        names = tuple(layer.name for layer in stack.layers)
        if self.layer not in names:
            raise ValueError(f"unknown optical layer {self.layer!r}")
        index = names.index(self.layer)
        interfaces = stack.interface_depth_A
        if (not np.isfinite([near, far]).all() or (index > 0 and near < interfaces[index-1])
                or (index < len(names)-1 and far > interfaces[index])):
            raise ValueError(f"uniform cell or sites extend outside optical layer {self.layer!r}")
        return index, near, far, vectors, counts, center, edges, offsets

    def _cell_identity(self):
        return None if self.uniform_cell is None else (self.uniform_cell._identity(), _array_identity(self.rotation))

    def _blocks(self, limit):
        if self.domain is None and self.site_count <= limit:
            yield self._positions, self._contrast, self._occupancy
            return
        if self.site_count > np.iinfo(np.intp).max:
            raise MemoryError("explicit site indices exceed addressable size; use recipe='compact'")
        base, vectors, counts = self._geometry()
        _, ny, nz = counts
        for start in range(0, self.site_count, limit):
            linear = np.arange(start, min(start + limit, self.site_count), dtype=np.intp)
            copy, site = np.divmod(linear, self.motif_size)
            ix, yz = np.divmod(copy, ny * nz)
            iy, iz = np.divmod(yz, nz)
            offset = np.column_stack((ix, iy, iz)) @ vectors.T
            yield base[site] + offset, self._contrast[site], self._occupancy[site]

    def materialize(self, *, max_bytes=256 * 2**20):
        """Return read-only lab positions, contrast and occupations for all sites.

        Uniform-cell subtraction is stored as geometry and contributes no
        sites to these arrays. Explicit arrays require bounded host storage.
        Use the named compact
        solver for large repeated motifs without materializing them.
        """
        if (type(max_bytes) is not int or max_bytes < 1):
            raise ValueError("max_bytes must be a positive integer")
        if self.domain is None:
            return self._positions, self._contrast, self._occupancy
        if self.site_count * 448 > max_bytes:
            raise MemoryError("explicit region exceeds the materialization budget")
        return tuple(frozen(array) for array in next(self._blocks(self.site_count)))

    @property
    def positions_A(self):
        """Laboratory positions (site, XYZ), in Å."""
        return self.materialize()[0]

    @property
    def contrast(self):
        """Laboratory electron contrast tensors at the elastic reference."""
        return self.materialize()[1]

    @property
    def occupancy(self):
        """Occupancy of each explicit site in [0, 1]."""
        return self.materialize()[2]

    def _domain_identity(self):
        if self.domain is None:
            return None
        if isinstance(self.domain, CoherenceDomain):
            return (self._resolved_window().provenance(), self.window_reference,
                    _array_identity(np.remainder(self.crystal.fractional, 1.)))
        return (self.domain.repeats.tolist(), self.domain.repeat_vectors_A.tolist(),
                self.domain.origin_A.tolist(), self.rotation.tolist())


def _surface_basis(direction):
    """Return the surface s and transverse p basis for a downward ray."""
    azimuth = surface_azimuth(direction)
    s = np.array([-np.sin(azimuth), np.cos(azimuth), 0.])
    return np.stack([s, np.cross(direction, s)])


def _mean_exponential(top, bottom, xp):
    """Mean exponential when both phase anchors can be attenuated."""
    take_top = top.real >= bottom.real
    anchor = xp.where(take_top, top, bottom)
    offset = xp.where(take_top, bottom - top, top - bottom)
    safe = xp.where(offset == 0, 1, offset)
    return xp.exp(anchor) * xp.where(offset == 0, 1, xp.expm1(offset) / safe)


def _uniform_phase(xp, slope, common, edge_xy, edge_depth, site_xy, site_depth):
    """Difference of site and volume phases about the least attenuated corner."""
    exponent = 1j * (slope[..., None] * edge_depth - edge_xy)
    increment = xp.where(exponent.real > 0, -exponent, exponent)
    corner = -.5 * increment.sum(axis=-1)
    small_edge = abs(increment) < .025
    z = xp.where(small_edge, increment, 0.)
    # (exp(z)-1)/z - 1, evaluated without losing the leading z/2 term.
    correction = z*(.5 + z*(1/6 + z*(1/24 + z*(1/120 + z*(1/720
                        + z*(1/5040 + z*(1/40320 + z/362880)))))))
    mean = _complex_expm1(xp, increment) / xp.where(small_edge, 1., increment)
    mean = xp.where(small_edge, 1.+correction, mean)
    cell_phase = xp.exp(common + corner)
    delta = 1j*(slope[..., None]*site_depth - site_xy)
    direct = xp.exp(common[..., None] + delta) - (cell_phase*mean.prod(axis=-1))[..., None]
    local = delta - corner[..., None]
    small = small_edge.all(axis=-1)[..., None] & (abs(local) < .125)
    a, b, c = (correction[..., i] for i in range(3))
    ab = a + b + a*b
    mean_correction = ab + c + ab*c
    near = _complex_expm1(xp, xp.where(small, local, 0.)) - mean_correction[..., None]
    return xp.where(small, cell_phase[..., None]*near, direct)


def _attenuated_repeat(xp, z, count):
    """Sum one axis with a nonpositive real exponent about its physical end."""
    phase = z.imag - (2*np.pi) * xp.rint(z.imag / (2*np.pi))
    z = z.real + 1j * phase
    zero = z == 0
    safe = xp.where(zero, -1., z)
    return xp.where(zero, count, xp.expm1(count*safe) / xp.expm1(safe))


def _coherent_regions(regions):
    regions = (regions,) if isinstance(regions, ScatteringRegion) else tuple(regions)
    if not regions or not all(isinstance(region, ScatteringRegion) for region in regions):
        raise TypeError("regions must contain one or more ScatteringRegion objects")
    return regions


def _validate_recipe(recipe, workspace_bytes):
    if recipe not in ("direct", "incident_reuse", "compact", "compact_fused", "translations", "auto"):
        raise ValueError("recipe must be direct, incident_reuse, compact, compact_fused, translations or auto")
    if (isinstance(workspace_bytes, (bool, np.bool_))
            or not isinstance(workspace_bytes, (int, np.integer)) or workspace_bytes < 1):
        raise ValueError("trial_workspace_bytes must be a positive integer")


class LayeredScattering:
    """Single-energy elastic DWBA plan for fixed incident and outgoing laboratory rays.

    Jones arrays use (ray, outgoing surface s/p, incoming surface s/p).
    Invalid exits at or below the surface are masked. The amplitudes retain
    the signed lateral phase and explicitly bilinear reciprocal field.

    The default recipe is the explicit sitewise solver. The incident_reuse
    trial accepts finite host layers within its workspace budget in bytes.
    The compact recipe factorizes identical repeats, including complex
    normal momentum. The explicit CUDA compact_fused trial uses a fused
    complex128 contraction on eligible finite-layer tiles. The translations
    recipe evaluates individual copies.
    Ineligible incident reuse switches to the sitewise solver. last_recipe records the most recent
    successful Jones evaluation's route. The auto recipe accepts a local
    recipe_registry for exact scopes approved through public Jones replay.
    """

    def __init__(self, stack, energy_eV, k_in, k_out, *, backend="numpy", device=None,
                 recipe="direct", trial_workspace_bytes=256 * 2**20, recipe_registry=None):
        self._initialize(stack, energy_eV, k_in, k_out, backend, device, recipe,
                         trial_workspace_bytes, recipe_registry, modes_in=None)

    def _with_rays(self, k_out, *, recipe=None):
        """Build an exit block tied to this plan's beam, stack, energy and device."""
        child = LayeredScattering.__new__(LayeredScattering)
        owner = self._modes_in[0]
        stack, energy, beam = self._incident_identity
        reuse = (stack is self.stack and energy == self.energy_eV and np.array_equal(beam, self.k_in)
                 and owner.backend is self.backend)
        child._initialize(self.stack, self.energy_eV, self.k_in, k_out, self.backend.name,
                          self.backend.device, self.recipe if recipe is None else recipe,
                          self.trial_workspace_bytes, self.recipe_registry if recipe is None else None,
                          modes_in=self._modes_in if reuse else None)
        return child

    def _initialize(self, stack, energy_eV, k_in, k_out, backend, device, recipe,
                    trial_workspace_bytes, recipe_registry, *, modes_in):
        _validate_recipe(recipe, trial_workspace_bytes)
        if recipe_registry is not None and recipe != "auto":
            raise ValueError("recipe_registry requires recipe='auto'")
        if recipe == "compact_fused" and backend != "cupy":
            raise ValueError("compact_fused requires the cupy backend")
        if not isinstance(stack, LayerStack):
            raise TypeError("stack must be a LayerStack")
        energy = real_array(energy_eV, "energy_eV")
        if energy.ndim != 0:
            raise ValueError("LayeredScattering requires one energy in eV")
        # An internal exit block inherits the already normalized beam verbatim.
        if modes_in is None:
            k_in = unit_vector(k_in, "k_in")
        k_out = np.atleast_2d(real_array(k_out, "k_out"))
        if k_in[2] >= 0 or k_out.ndim != 2 or k_out.shape[1] != 3 or not len(k_out):
            raise ValueError("require downward k_in and one or more outgoing unit rays")
        if not np.allclose(np.linalg.norm(k_out, axis=-1), 1, atol=1e-12, rtol=0):
            raise ValueError("k_out must have unit Cartesian rows")
        valid = k_out[:, 2] > 0
        angle_out = np.rad2deg(np.arcsin(np.clip(np.where(valid, k_out[:, 2], 1.), 0, 1)))
        if modes_in is None:
            angle_in = np.rad2deg(np.arcsin(np.clip(-k_in[2], -1, 1)))
            modes_in = tuple(stack.solve(energy, angle_in, key, backend=backend, device=device) for key in "sp")
        modes_rev = tuple(stack.solve(energy, angle_out, key, backend=backend, device=device) for key in "sp")
        self.stack = stack
        self.recipe = recipe
        self.recipe_registry = recipe_registry
        self.trial_workspace_bytes = int(trial_workspace_bytes)
        self.last_recipe = None
        self.last_cell_regions = 0
        self.last_stable_regions = 0
        self.last_fused_tiles = 0
        self.population_recipes = {}
        self.energy_eV = float(energy)
        self.backend = modes_in[0].backend
        self.valid = frozen(valid)
        self.k_in = frozen(k_in)
        self.k_out = frozen(k_out)
        self.incoming_basis = frozen(_surface_basis(k_in))
        basis, _ = outgoing_analyzers(k_in, k_out, None, default="surface")
        self.outgoing_basis = frozen(basis)
        scale = 2 * np.pi * np.sqrt(stack.layers[0].permittivity(energy)[0].real) / wavelength_A(energy)
        self.q_lab_Ainv = frozen(scale * (k_out - k_in))
        self._modes_in = modes_in
        self._incident_identity = self.stack, self.energy_eV, self.k_in
        self._modes_rev = modes_rev
        self._azi_in = np.rad2deg(surface_azimuth(k_in))
        self._azi_rev = np.rad2deg(surface_azimuth(k_out, reciprocal=True))

    def _incident_fields(self, layer, depths, *, paths):
        fields = [mode.field(layer, depths, azimuth_deg=self._azi_in, return_paths=paths)
                  for mode in self._modes_in]
        return self.backend.xp.stack(fields, axis=1)

    def _reverse_fields(self, layer, depths, *, paths):
        fields = [mode.field(layer, depths[:, None], azimuth_deg=self._azi_rev, return_paths=paths)
                  for mode in self._modes_rev]
        return self.backend.xp.stack([-fields[0], fields[1]], axis=2)

    def _fields(self, layer, depths, *, paths):
        return (self._incident_fields(layer, depths, paths=paths),
                self._reverse_fields(layer, depths, paths=paths))

    def jones_recipe_scope(self, regions, *, return_paths=False):
        """Fingerprint a Jones workload and runtime for local recipe qualification."""
        regions = _coherent_regions(regions)
        device_address = None
        if self.backend.name == "cupy":
            device_address = self.backend.xp.cuda.Device(self.backend.device).pci_bus_id
        geometry = stable_digest({
            "format": LAYERED_REGISTRY_FORMAT, "pci_bus_id": device_address,
            "k_in": _array_identity(self.k_in), "k_out": _array_identity(self.k_out),
            "energy_eV": self.energy_eV, "paths": bool(return_paths),
            "layers": tuple((layer.name, layer.thickness_nm) for layer in self.stack.layers),
            "positions": tuple((_array_identity(region._positions), _array_identity(region._offsets), region._domain_identity()) for region in regions),
            "host_layers": tuple(region.layer for region in regions),
            **({"uniform_cells": tuple(region._cell_identity() for region in regions)}
               if any(region.uniform_cell is not None for region in regions) else {}),
        })
        response = stable_digest({
            "permittivity": tuple(_array_identity(layer.permittivity(self.energy_eV)) for layer in self.stack.layers),
            "contrast": tuple(_array_identity(region._contrast) for region in regions),
            "occupancy": tuple(_array_identity(region._occupancy) for region in regions),
            "elastic": tuple((region._elastic_reference, tuple((k, _array_identity(w)) for k, w in region._elastic_terms))
                             for region in regions),
        })
        options = {"device": self.backend.device, "precision": "complex128",
                   "workspace_bytes": self.trial_workspace_bytes, "phase_cache": False}
        return recipe_scope(self.backend.name, options, "layered_jones", geometry, response)

    def _reuse_layers(self, regions):
        """Return finite host indices when the exact trial has workspace."""
        films = {layer.name: index for index, layer in enumerate(self.stack.layers[1:-1], 1)}
        indices = tuple(films.get(region.layer) for region in regions)
        if None in indices:
            return None
        rays = len(self.valid)
        sites = max(region.site_count for region in regions)
        # One live ray-by-site phase block, its construction temporaries, and small field arrays.
        estimate = 64 * rays * sites + 4096 * (rays + sites)
        budget, self.last_workspace_limit = working_space(self.backend, self.trial_workspace_bytes)
        self.last_workspace_bytes = budget
        return indices if estimate <= budget else None

    def _reuse_paths(self, layer, sites, index, lateral, *, fused=False):
        """Keep both incident fields and paths per site, then contract each exit phase."""
        xp = self.backend.xp
        top, bottom = self.stack.interface_depth_A[index-1:index+1]
        position, contrast, occupancy = sites
        depths = -position[:, 2]
        # The shared field evaluator checks the declared host for every site.
        incident = self._incident_fields(layer, depths, paths=True)
        reverse = self._reverse_fields(layer, np.array([top, bottom]), paths=True)
        tensor = xp.asarray(contrast) * xp.asarray(occupancy[:, None, None])
        source = xp.einsum("sqp,savp->savq", tensor, incident).reshape(len(depths), 12)
        plane = position[:, :2]
        fused = (fused and 64 <= len(plane) <= 4096
                 and np.max(abs(self.q_lab_Ainv[:, :2]), axis=0) @ np.max(abs(plane), axis=0) <= 128.)
        position = xp.asarray(plane)
        lateral_phase = None
        if fused:
            from ._cuda_phase import projected_phase

            self.last_fused_tiles += 1
        else:
            lateral_phase = xp.exp(-1j * (position @ lateral.T)).T
        paths = xp.empty((len(self.valid), 2, 2, 2, 2), dtype=xp.complex128)
        for polarization, mode in enumerate(self._modes_rev):
            height = mode.depth_wave_number_Ainv[:, index, None]
            for path, distance in enumerate((depths - top, bottom - depths)):
                # Passive height has a nonnegative imaginary part. Distances
                # from the corresponding interface are nonnegative, even
                # in thick or strongly absorbing films.
                distance = xp.asarray(distance)
                if fused:
                    projected = projected_phase(xp, lateral, position, height[:, 0], distance, source)
                else:
                    phase = xp.exp(1j * (height * distance))
                    phase *= lateral_phase
                    projected = phase @ source
                    del phase
                projected = projected.reshape(len(self.valid), 2, 2, 3)
                exit_vector = reverse[path, :, polarization, path]
                paths[:, polarization, :, path, :] = xp.einsum("ravq,rq->rav", projected, exit_vector)
                del projected
        return paths

    def _site_limit(self):
        # Temporary backward fields and contractions dominate one site per ray.
        return max(1, self.trial_workspace_bytes // (512 * len(self.valid)))

    def _sitewise_jones(self, regions, lateral, return_paths, *, per_copy=False):
        xp = self.backend.xp
        shape = (len(self.valid), 2, 2, 2, 2) if return_paths else (len(self.valid), 2, 2)
        channels = xp.zeros(shape, complex)
        expression = "srbuq,sqp,savp,sr->rbauv" if return_paths else "srbq,sqp,sap,sr->rba"
        limit = self._site_limit()
        for region in regions:
            block = min(limit, region.motif_size) if per_copy else limit
            for positions, contrast, occupancy in region._blocks(block):
                incident, backward = self._fields(region.layer, -positions[:, 2], paths=return_paths)
                contrast = xp.asarray(contrast) * xp.asarray(occupancy[:, None, None])
                phase = xp.exp(-1j * (xp.asarray(positions[:, :2]) @ lateral.T))
                channels += xp.einsum(expression, backward, contrast, incident, phase, optimize=True)
        return channels

    def _lateral_and_depth_shape(self, index, vectors, counts, lateral, extent):
        """Separate modest oblique attenuation from a physical motif evaluation."""
        xp = self.backend.xp
        incoming = xp.stack([m.depth_wave_number_Ainv[..., index] for m in self._modes_in])
        outgoing = xp.stack([m.depth_wave_number_Ainv[:, index] for m in self._modes_rev], axis=1)
        if extent * (float(abs(incoming.imag).max()) + float(abs(outgoing.imag).max())) > 32:
            return None
        sign = xp.asarray([1., -1.])
        slope = (outgoing[:, :, None, None, None] * sign[None, None, None, :, None]
                 + incoming[None, None, :, None, None] * sign[None, None, None, None, :])
        shape = 1.
        for axis, count in enumerate(counts):
            if count == 1:
                continue
            step = vectors[:, axis]
            phase = (lateral @ xp.asarray(step[:2]))[:, None, None, None, None]
            z = 1j * (-slope * step[2] - phase)
            reverse = z.real > 0
            # The growth bound keeps this factor representable. Strongly
            # attenuating domains use _momentum_block's physical end anchor.
            anchor = xp.exp(xp.where(reverse, (count-1)*z, 0.))
            shape = shape * anchor * _attenuated_repeat(xp, xp.where(reverse, -z, z), count)
        return shape

    def _compact_jones(self, regions, lateral, *, fused=False):
        xp = self.backend.xp
        total = xp.zeros((len(self.valid), 2, 2, 2, 2), dtype=xp.complex128)
        names = tuple(item.name for item in self.stack.layers)
        for region in regions:
            if region.layer not in names:
                raise ValueError(f"unknown optical layer {region.layer!r}")
            index = names.index(region.layer)
            positions, vectors, counts = region._geometry()
            endpoints = -vectors[2] * (np.array(counts, dtype=float) - 1)
            depths = -positions[:, 2]
            near = float(depths.min() + np.minimum(endpoints, 0).sum())
            far = float(depths.max() + np.maximum(endpoints, 0).sum())
            if not np.isfinite([near, far]).all():
                raise ValueError("finite domain exceeds the representable layer bounds")
            # For purely lateral translations all paths share the same real
            # shape amplitude, and the existing incident contraction is cheaper.
            lateral_only = np.all(endpoints == 0) and 0 < index < len(names) - 1
            scale = None
            if lateral_only:
                scale = 1.
                if region.domain is not None:
                    vectors_xy = xp.asarray(region.rotation[:2])
                    q_crystal = lateral @ vectors_xy
                    # Positions already contain the domain origin.
                    scale = shape_amplitude(xp, q_crystal, region.domain, include_origin=False)
                    scale = scale[:, None, None, None, None]
            elif 0 < index < len(names) - 1:
                top, bottom = self.stack.interface_depth_A[index-1:index+1]
                if near < top or far > bottom:
                    raise ValueError(f"depth_A lies outside layer {region.layer!r}")
                scale = self._lateral_and_depth_shape(index, vectors, counts, lateral, abs(endpoints).sum())
            limit = self._site_limit()
            for start in range(0, region.motif_size, limit):
                part = slice(start, start+limit)
                sites = positions[part], region._contrast[part], region._occupancy[part]
                if scale is not None:
                    total += self._reuse_paths(region.layer, sites, index, lateral, fused=fused) * scale
                else:
                    total += self._momentum_block(region.layer, index, sites, lateral, near, far, vectors, counts)
        return total

    def _centered_region(self, region, *, explicit):
        """Use small local phases when occupied motif coefficients nearly cancel."""
        if not 2 <= region.motif_size <= 32:
            return None
        positions, vectors, counts = region._geometry()
        if explicit and max(counts) > 16384:
            return None
        offsets = region._offsets - region._offsets[0]
        span = np.max(abs(offsets), axis=0)
        if np.max(abs(self.q_lab_Ainv[:, :2]), axis=0) @ span[:2] >= .05:
            return None
        terms = region._contrast * region._occupancy[:, None, None]
        mass = abs(terms).sum(axis=0)
        if not np.any(abs(terms.sum(axis=0)) < .125 * mass):
            return None
        names = tuple(layer.name for layer in self.stack.layers)
        if region.layer not in names:
            raise ValueError(f"unknown optical layer {region.layer!r}")
        index = names.index(region.layer)
        if span[2]:
            incident = max(float(abs(m.depth_wave_number_Ainv[..., index]).max()) for m in self._modes_in)
            exit = max(float(abs(m.depth_wave_number_Ainv[..., index]).max()) for m in self._modes_rev)
            if (incident + exit) * span[2] >= .05:
                return None
        total = np.array([complex(fsum(column.real), fsum(column.imag))
                          for column in terms.reshape(-1, 9).T]).reshape(3, 3)
        ends = -vectors[2] * (np.array(counts, dtype=float) - 1)
        near = -positions[:, 2].max() + np.minimum(ends, 0).sum()
        far = -positions[:, 2].min() + np.maximum(ends, 0).sum()
        return index, near, far, vectors, counts, (offsets, total)

    def jones(self, regions, *, return_paths=False):
        """Coherently sum all sites and regions before forming the measured intensity.

        If requested, return trailing path axes (reciprocal, incident) in
        downward/upward order. All positions use one common laboratory origin.
        Independent grain or center populations require separate solves.
        """
        regions = _coherent_regions(regions)
        if any(isinstance(region.domain, CoherenceDomain) for region in regions):
            return self.window_statistics(regions, return_paths=return_paths)
        recipe = self.recipe
        if recipe == "auto" and self.recipe_registry is not None:
            scope = self.jones_recipe_scope(regions, return_paths=return_paths)
            recipe = selected_layered_recipe(self.recipe_registry, scope)
        if any(region._elastic_terms for region in regions):
            with self.backend.context():
                xp = self.backend.xp
                transfer = np.linalg.norm(self.q_lab_Ainv, axis=1)
                static, elastic = [], []
                for region in regions:
                    for term, coefficient in region._response_terms(transfer):
                        if coefficient is None:
                            static.append(term)
                        else:
                            elastic.append((term, coefficient))
                result = self._jones_static(static, recipe, return_paths)
                routes = {self.last_recipe}
                stable, fused = self.last_stable_regions, self.last_fused_tiles
                cells = self.last_cell_regions
                for term, coefficient in elastic:
                    values = self._jones_static((term,), recipe, return_paths)
                    multiplier = xp.asarray(coefficient).reshape((len(transfer),) + (1,)*(values.ndim-1))
                    result += values * multiplier
                    routes.add(self.last_recipe)
                    stable += self.last_stable_regions
                    fused += self.last_fused_tiles
                    cells += self.last_cell_regions
                self.last_cell_regions = cells
                self.last_recipe = routes.pop() if len(routes) == 1 else "mixed"
                self.last_stable_regions, self.last_fused_tiles = stable, fused
                return result
        return self._jones_static(regions, recipe, return_paths)

    def _window_inputs(self, regions, return_paths=False, max_lags=257):
        return dict(layered=physical_layered(self, [_coherent_regions(regions)]),
                    return_paths=bool(return_paths), max_lags=max_lags)

    def _window_power_inputs(self, regions, fields, coherency, analyzer_basis, max_lags):
        return self._window_inputs(regions, max_lags=max_lags) | dict(
            fields=array_identity(fields), coherency=array_identity(coherency), analyzer=array_identity(analyzer_basis))

    def window_power(self, regions, *, fields=None, coherency=None, analyzer_basis=None, method="auto", max_lags=257,
                     recipe_registry=None):
        """Project the second moment of a statistical window within a fixed stack.

        Pass a coherent region or region group supported by the prepared layer
        geometry. The box must fit inside its homogeneous layer. Jones paths
        interfere within the region before powers are formed. Supply transverse
        lab-frame Jones fields or coherencies and an optional analyzer reference.

        Return native analyzed powers with axes (ray, analyzer, incident) in e²,
        first per expected cell and then per window, followed by the signed mean
        Jones amplitude (ray, 2, 2) and diagnostics. Dividing by expected cell
        count gives per-cell power. The squared mean amplitude alone leaves out
        window fluctuations. The route and lag cap control statistical
        convergence. Fixed-stack propagation includes attenuation.
        """
        regions = _coherent_regions(regions)
        physical = lambda: self._window_power_inputs(regions, fields, coherency, analyzer_basis, max_lags)

        def execute(route):
            from dataclasses import replace

            stats = self._window_statistics(regions, route, False, max_lags)
            raw = self.intensity(replace(stats, per_cell=stats.per_window), fields=fields, coherency=coherency,
                                 analyzer_basis=analyzer_basis)
            normalized = raw/stats.diagnostics["expected_cells"]
            return normalized, raw, stats.mean_amplitude.reshape(-1, 2, 2), stats.diagnostics | {
                "imaginary_peak": max((tile["max_hermitian_residual_e2"]/max(1., float(abs(normalized).max()))
                                       for tile in stats.diagnostics.get("tiles", ())), default=0.)}

        return workflow_call("CDWB", self.backend, self.trial_workspace_bytes, physical, method, recipe_registry, execute)

    def window_statistics(self, regions, *, method="auto", return_paths=False, max_lags=257, recipe_registry=None):
        """Return the mean and second moment of one fixed-layer coherence box.

        The default channels are flattened Jones elements in outgoing,
        incoming order. The optional path result retains the signed reciprocal
        and incident mode axes in the same order as the deterministic solver.
        """
        regions = _coherent_regions(regions)
        return workflow_call("CDWB", self.backend, self.trial_workspace_bytes,
                             lambda: self._window_inputs(regions, return_paths, max_lags), method, recipe_registry,
                             lambda route: self._window_statistics(regions, route, return_paths, max_lags))

    def _window_statistics(self, regions, method, return_paths, max_lags):
        if not all(isinstance(region.domain, CoherenceDomain) for region in regions):
            raise UnsupportedCoherenceModelError("coherent statistical groups must share a registered box")
        first = regions[0]
        box = first._resolved_window()
        expected = box.provenance()
        if any(r.layer != first.layer or r.window_reference != first.window_reference or
               r._resolved_window().provenance() != expected for r in regions[1:]):
            raise UnsupportedCoherenceModelError("coherent statistical regions must share phase, geometry and host")
        layers = tuple(layer.name for layer in self.stack.layers)
        if first.layer not in layers:
            raise ValueError(f"unknown optical layer {first.layer!r}")
        layer = layers.index(first.layer)
        vertices = box.vertices_A
        depths = -vertices[:, 2]
        interfaces = self.stack.interface_depth_A
        if ((layer and depths.min() < interfaces[layer-1]) or
                (layer < len(layers)-1 and depths.max() > interfaces[layer])):
            index = int(np.argmax(depths) if layer < len(layers)-1 and depths.max() > interfaces[layer]
                        else np.argmin(depths))
            raise UnsupportedCoherenceModelError(
                f"coherence box vertex {index} at depth {depths[index]:.9g} Å crosses layer {first.layer!r}"
            )
        if method == "auto":
            method = "path_overlap"
        channels = 16 if return_paths else 4
        site_count = sum(region.motif_size for region in regions)
        per_ray = 16*site_count*16*(9+channels)
        width = self.trial_workspace_bytes//per_ray
        if not width:
            raise MemoryError(f"statistical DWBA needs {per_ray} bytes for one ray of path coefficients")
        xp = self.backend.xp
        with self.backend.context():
            mean = xp.full((len(self.valid), channels), xp.nan, dtype=xp.complex128)
            power = xp.full((len(self.valid), channels, channels), xp.nan, dtype=xp.complex128)
            live = np.flatnonzero(self.valid)
            diagnostics = expected | dict(executed=method, normalization="per_expected_cell", ray_block=width,
                                          precision="complex128", layer=first.layer, backend=self.backend.name,
                                          path_axes=["outgoing", "incoming", "reciprocal", "incident"])
            for start in range(0, len(live), width):
                ids = live[start:start+width]
                plan = self if len(ids) == len(self.valid) else self._with_rays(self.k_out[ids])
                data, rates = plan._window_paths(regions, box, vertices, depths, layer, return_paths)
                fractions = np.concatenate([region.crystal.fractional for region in regions])
                result = box_moments(plan.backend, box, fractions, data, rates, reference=first.window_reference,
                                     method=method, workspace_bytes=self.trial_workspace_bytes, max_lags=max_lags)
                mean[ids], power[ids] = result.mean_amplitude, result.per_window
                diagnostics.setdefault("tiles", []).append(result.diagnostics)
            self.last_recipe = method if len(live) else "no outgoing support"
            self.backend.synchronize()
            return CoherenceMoments(mean, power/box.expected_cells, power, diagnostics)

    def _window_paths(self, regions, box, vertices, depths, layer, return_paths):
        xp = self.backend.xp
        channels = 16 if return_paths else 4
        incoming, reverse = self._fields(regions[0].layer, depths, paths=True)
        sign = xp.asarray([1., -1.])
        slope_in = xp.stack([m.depth_wave_number_Ainv[..., layer] for m in self._modes_in])[:, None]*sign
        slope_out = xp.stack([m.depth_wave_number_Ainv[..., layer] for m in self._modes_rev], axis=1)[..., None]*sign
        lateral = xp.asarray(self.q_lab_Ainv[:, :2])
        transfer = np.linalg.norm(self.q_lab_Ainv, axis=-1)
        lat_by_axis = lateral @ xp.asarray(box.direct_A[:2])
        lab = xp.asarray(vertices)
        axis_code = xp.asarray([4, 2, 1])
        factors = []
        for region in regions:
            tensor = xp.asarray(region._contrast)[None]
            if region._elastic_terms:
                scalar = sum(weights[None, :]*(atomic_f0(element, transfer)[:, None]-
                                               atomic_f0(element, region._elastic_reference))
                             for element, weights in region._elastic_terms)
                tensor = tensor + xp.asarray(scalar)[..., None, None]*xp.eye(3)
            factors.append(xp.broadcast_to(tensor, (len(lateral), *tensor.shape[1:])) *
                           xp.asarray(region._occupancy)[None, :, None, None])
        tensor = xp.concatenate(factors, axis=1)
        rates, coefficients, shared = [], [], {}
        same_propagation = (bool(xp.array_equal(slope_in[0], slope_in[1])) and
                            bool(xp.array_equal(slope_out[:, 0], slope_out[:, 1])))
        ray = xp.arange(len(lateral))
        for out_pol, in_pol, out_path, in_path in product(range(2), repeat=4):
            depth = slope_out[:, out_pol, out_path]+slope_in[in_pol, in_path]
            exponent = -1j*(lat_by_axis+depth[:, None]*xp.asarray(box.direct_A[2]))
            at = (exponent.real > 0.) @ axis_code
            rv = reverse[at, ray, out_pol, out_path]
            iv = incoming[at, in_pol, in_path]
            if not bool(xp.any(rv)) or not bool(xp.any(iv)):
                continue
            values = xp.einsum("rx,rsxy,ry->rs", rv, tensor, iv, optimize=True)
            values *= xp.exp(-1j*(lateral*lab[at, :2]).sum(axis=-1))[:, None]
            component = np.ravel_multi_index((out_pol, in_pol, out_path, in_path), (2, 2, 2, 2))
            if not return_paths:
                component //= 4
            key = (out_path, in_path)
            if same_propagation and key in shared:
                coefficients[shared[key]][..., component] = values
                continue
            shared[key] = len(rates)
            plane = xp.zeros((*values.shape, channels), dtype=xp.complex128)
            plane[..., component] = values
            rates.append(exponent)
            coefficients.append(plane)
        if not coefficients:
            return (xp.zeros((len(ray), 1, tensor.shape[1], channels), dtype=xp.complex128),
                    xp.zeros((len(ray), 1, 3), dtype=xp.complex128))
        return xp.stack(coefficients, axis=1), xp.stack(rates, axis=1)

    def _analyzed_window_gram(self, moments, analyzer_basis):
        xp = self.backend.xp
        target, _ = outgoing_analyzers(self.k_in, self.k_out, analyzer_basis, default="surface")
        analyzer = xp.asarray(target @ self.outgoing_basis.swapaxes(-1, -2))
        basis = moments.per_cell.reshape(-1, 2, 2, 2, 2)
        return xp.einsum("rao,roibj,rab->raji", analyzer, basis, analyzer.conj(), optimize=True)

    def _jones_static(self, regions, recipe, return_paths):
        with self.backend.context():
            xp = self.backend.xp
            lateral = xp.asarray(self.q_lab_Ainv[:, :2])
            cells = [region for region in regions if region.uniform_cell is not None]
            regions = [region for region in regions if region.uniform_cell is None]
            self.last_cell_regions = len(cells)
            indices = self._reuse_layers(regions) if recipe == "incident_reuse" and regions else None
            stable, ordinary = [], []
            for region in regions:
                centered = self._centered_region(region, explicit=recipe not in ("compact", "compact_fused"))
                if centered is None:
                    ordinary.append(region)
                else:
                    stable.append((region, centered))
            self.last_stable_regions = len(stable)
            self.last_fused_tiles = 0
            if indices is not None:
                indices = tuple(idx for region, idx in zip(regions, indices, strict=True) if region in ordinary)
            regions = ordinary
            self.last_recipe = "direct"
            channels = None
            if recipe in ("compact", "compact_fused"):
                fused = recipe == "compact_fused" and self.backend.name == "cupy"
                if fused:
                    try:
                        channels = self._compact_jones(regions, lateral, fused=True)
                    except xp.cuda.memory.OutOfMemoryError:
                        self.last_fused_tiles = 0
                if channels is None:
                    channels = self._compact_jones(regions, lateral)
                if not return_paths:
                    channels = channels.sum(axis=(-1, -2))
                self.last_recipe = "compact_fused" if self.last_fused_tiles else "compact"
            elif recipe == "translations":
                channels = self._sitewise_jones(regions, lateral, return_paths, per_copy=True)
                self.last_recipe = recipe
            elif indices is not None:
                exhausted = (MemoryError, xp.cuda.memory.OutOfMemoryError) if self.backend.name == "cupy" else MemoryError
                try:
                    for region, index in zip(regions, indices, strict=True):
                        sites = next(region._blocks(region.site_count))
                        contribution = self._reuse_paths(region.layer, sites, index, lateral)
                        if channels is None:
                            channels = contribution
                        else:
                            channels += contribution
                    if channels is not None and not return_paths:
                        channels = channels.sum(axis=(-1, -2))
                except exhausted:
                    channels = None
                else:
                    self.last_recipe = "incident_reuse"
            if channels is None:
                channels = self._sitewise_jones(regions, lateral, return_paths)
            for region, (index, near, far, vectors, counts, centered) in stable:
                values = self._momentum_block(
                    region.layer, index, (region._geometry()[0], region._contrast, region._occupancy),
                    lateral, near, far, vectors, counts, centered=centered, explicit_repeat=recipe not in ("compact", "compact_fused"),
                )
                channels += values if return_paths else values.sum(axis=(-1, -2))
            if cells:
                explicit = recipe not in ("compact", "compact_fused")
                for region in cells:
                    values = self._cell_paths(region, lateral, explicit_repeat=explicit)
                    channels += values if return_paths else values.sum(axis=(-1, -2))
                cell_route = "direct" if explicit else "compact"
                if not ordinary and not stable:
                    self.last_recipe = cell_route
                elif self.last_recipe != cell_route:
                    self.last_recipe = "mixed"
            mask = xp.asarray(self.valid).reshape((len(self.valid),) + (1,)*(channels.ndim - 1))
            return xp.where(mask, channels, xp.nan)

    def prepare_azimuth(self, region, **options):
        """Prepare one coherent motif for weighted independent rotations about lab Z."""
        from .azimuth import PreparedAzimuth

        return PreparedAzimuth(self, region, **options)

    def intensity(self, jones, *, fields=None, coherency=None, analyzer_basis=None):
        """Use fixed Cartesian incident pure or mixed fields and return analyzer intensities."""
        selection = analyzer_reference(analyzer_basis)
        if (fields is None) == (coherency is None):
            raise ValueError("provide exactly one of fields or coherency")
        with self.backend.context():
            xp = self.backend.xp
            if isinstance(jones, CoherenceMoments):
                if jones.per_cell.shape != (len(self.valid), 4, 4):
                    raise ValueError("statistical intensity requires the coherent sum of signed paths")
                if fields is not None:
                    vectors = polarization_vectors(self.k_in, fields) @ self.incoming_basis.T
                    modes = vectors[..., None]
                else:
                    density = self.incoming_basis @ coherency_matrices(self.k_in, coherency) @ self.incoming_basis.T
                    values, vectors = np.linalg.eigh(density)
                    modes = vectors*np.sqrt(np.maximum(0., values))[:, None, :]
                requested, _ = outgoing_analyzers(self.k_in, self.k_out, selection, default="surface")
                analyzer = xp.asarray(requested @ self.outgoing_basis.swapaxes(-1, -2))
                contraction = xp.einsum("rao,sik->raskoi", analyzer, xp.asarray(modes))
                contraction = contraction.reshape(*contraction.shape[:-2], 4)
                return xp.einsum("rasku,ruv,raskv->ras", contraction, jones.per_cell, contraction.conj(),
                                 optimize=True).real
            jones = xp.asarray(jones)
            if jones.shape != (len(self.valid), 2, 2):
                raise ValueError("Jones array must have shape (ray, analyzer, incoming)")
            if selection is not None:
                requested, _ = outgoing_analyzers(self.k_in, self.k_out, selection, default="surface")
                jones = xp.asarray(requested @ self.outgoing_basis.swapaxes(-1, -2)) @ jones
            basis = xp.asarray(self.incoming_basis)
            if fields is not None:
                coefficients = xp.asarray(polarization_vectors(self.k_in, fields)) @ basis.T
                return abs(jones @ coefficients.T)**2
            density = xp.asarray(coherency_matrices(self.k_in, coherency))
            polarizations = basis @ density @ basis.T
            return xp.einsum("rbi,cij,rbj->rbc", jones, polarizations, jones.conj()).real

    def population(self, members, *, weights=None, fields=None, coherency=None, analyzer_basis=None,
                   window_method="auto"):
        """Average intensities over independent groups of explicitly placed coherent regions."""
        members = tuple(members)
        probability, _ = probabilities(weights, len(members))
        self.population_recipes = {}
        out = None
        with self.backend.context():
            for group, mass in zip(members, probability, strict=True):
                if mass > 0:
                    regions = _coherent_regions(group)
                    if any(isinstance(region.domain, CoherenceDomain) for region in regions):
                        response = self.window_statistics(regions, method=window_method)
                    else:
                        response = self.jones(regions)
                    term = mass * self.intensity(
                        response, fields=fields, coherency=coherency, analyzer_basis=analyzer_basis,
                    )
                    out = term if out is None else out + term
                route = self.last_recipe
                self.population_recipes[route] = self.population_recipes.get(route, 0) + 1
        return out

    def _termination_inputs(self, groups, mixtures, fields, coherency, analyzer_basis):
        return dict(layered=physical_layered(self, groups), mixtures=array_identity(mixtures),
                    fields=array_identity(fields), coherency=array_identity(coherency),
                    analyzer=array_identity(analyzer_basis))

    def termination_mixture(self, members, mixtures, *, fields=None, coherency=None, analyzer_basis=None,
                            method="auto", recipe_registry=None, audit_signed=False):
        """Return independent finite-cut powers and normalized mixtures of them."""
        groups = tuple(_coherent_regions(group) for group in members)
        physical = lambda: self._termination_inputs(groups, mixtures, fields, coherency, analyzer_basis)
        return workflow_call("CMIX", self.backend, self.trial_workspace_bytes, physical, method, recipe_registry,
                             lambda route: self._termination_mixture(groups, mixtures, fields, coherency,
                                                                    analyzer_basis, route, audit_signed))

    def _termination_mixture(self, groups, mixtures, fields, coherency, analyzer_basis, method, audit_signed):
        if method not in ("termination_loop", "termination_batch"):
            raise ValueError("unknown termination mixture method")
        if not groups or any(isinstance(region.domain, CoherenceDomain) for group in groups for region in group):
            raise ValueError("termination mixtures require explicit deterministic groups")
        weights = np.atleast_2d(real_array(mixtures, "termination mixtures"))
        if weights.ndim != 2 or weights.shape[1] != len(groups) or not len(weights):
            raise ValueError("provide one mass per termination in every mixture")
        mass = np.stack([probabilities(row, len(groups))[0] for row in weights])
        xp = self.backend.xp
        with self.backend.context():
            if method == "termination_loop":
                results = [self.jones(group, return_paths=audit_signed) for group in groups]
                paths = results if audit_signed else None
                values = [value.sum(axis=(-1, -2)) for value in results] if audit_signed else results
            else:
                from .experiments import Beam
                from .spectral_batch import SpectralBatch

                if not self.valid.all():
                    raise ValueError("termination batching needs supported outgoing rays")
                beam = Beam(self.k_in, fields=fields, coherency=coherency)
                batch = SpectralBatch(self.backend, self.stack, [self.energy_eV], [self.k_in], [groups],
                                      np.ones(len(groups)), [beam], self.k_out, analyzer_basis,
                                      pose_block=len(groups), workspace_bytes=self.trial_workspace_bytes)
                _, batched = batch.evaluate(return_paths=True)
                paths = [batched[entry][0] for entry in range(len(groups))]
                values = [value.sum(axis=(-1, -2)) for value in paths]
            power = xp.stack([self.intensity(jones, fields=fields, coherency=coherency,
                                            analyzer_basis=analyzer_basis) for jones in values])
            mixed = xp.einsum("dt,trai->drai", xp.asarray(mass), power)
            self.backend.synchronize()
            details = dict(executed=method, normalized_weights=mass.tolist(), imaginary_peak=0.)
            if audit_signed:
                details.update(J_sp_mean=xp.stack(values), signed_paths=xp.stack(paths))
            return power, mixed, details

    def jones_momentum(self, region):
        """Return four coherent paths using each path's complex depth momentum.

        This reference uses the same finite sites as jones and exposes its
        (reciprocal, incident) path axes. Each exponential references the
        least attenuated site depth for that path, controlling its magnitude.
        """
        if not isinstance(region, ScatteringRegion):
            raise TypeError("region must be a ScatteringRegion")
        if region._elastic_terms:
            with self.backend.context():
                xp = self.backend.xp
                transfer = np.linalg.norm(self.q_lab_Ainv, axis=1)
                terms = region._response_terms(transfer)
                base, _ = next(terms)
                result = self.jones_momentum(base)
                for term, coefficient in terms:
                    result += self.jones_momentum(term) * xp.asarray(coefficient)[:, None, None, None, None]
                return result
        names = tuple(medium.name for medium in self.stack.layers)
        if region.layer not in names:
            raise ValueError(f"unknown optical layer {region.layer!r}")
        index = names.index(region.layer)
        with self.backend.context():
            xp = self.backend.xp
            lateral = xp.asarray(self.q_lab_Ainv[:, :2])
            result = xp.zeros((len(self.valid), 2, 2, 2, 2), dtype=xp.complex128)
            centered = self._centered_region(region, explicit=True) if region.uniform_cell is None else None
            if region.uniform_cell is not None:
                result = self._cell_paths(region, lateral, explicit_repeat=True)
            elif centered is None:
                for sites in region._blocks(self._site_limit()):
                    depths = -sites[0][:, 2]
                    result += self._momentum_block(region.layer, index, sites, lateral, depths.min(), depths.max())
            else:
                _, near, far, vectors, counts, local = centered
                sites = region._geometry()[0], region._contrast, region._occupancy
                result = self._momentum_block(region.layer, index, sites, lateral, near, far,
                                              vectors, counts, centered=local, explicit_repeat=True)
            return xp.where(xp.asarray(self.valid)[:, None, None, None, None], result, xp.nan)

    def _cell_paths(self, region, lateral, *, explicit_repeat):
        xp = self.backend.xp
        index, near, far, vectors, counts, center, edges, offsets = region._cell_geometry(self.stack)
        paths = xp.zeros((len(self.valid), 2, 2, 2, 2), dtype=xp.complex128)
        limit = self._site_limit()
        for start in range(0, region.motif_size, limit):
            part = slice(start, start + limit)
            sites = offsets[part], region._contrast[part], region._occupancy[part]
            paths += self._momentum_block(region.layer, index, sites, lateral, near, far, vectors, counts,
                                          cell=(center, edges), explicit_repeat=explicit_repeat)
        return paths

    def _momentum_block(self, host, index, sites, lateral, near, far, vectors=None, counts=(),
                        *, centered=None, cell=None, explicit_repeat=False):
        xp = self.backend.xp
        positions, contrasts, occupancy = sites
        incoming, reverse = self._fields(host, np.array([near, far]), paths=True)
        sign = xp.asarray([1, -1])
        slope_in = xp.stack([m.depth_wave_number_Ainv[..., index] for m in self._modes_in])[:, None] * sign
        slope_out = xp.stack([m.depth_wave_number_Ainv[..., index] for m in self._modes_rev], axis=1)[..., None] * sign
        slope = slope_out[:, :, None, :, None] + slope_in[None, None, :, None, :]
        choose_near = slope.imag >= 0
        anchor = xp.where(choose_near, near, far)
        inc = xp.where(choose_near[..., None], incoming[0, None, None, :, None, :, :],
                       incoming[1, None, None, :, None, :, :])
        rev = xp.where(choose_near[..., None], reverse[0, :, :, None, :, None, :],
                       reverse[1, :, :, None, :, None, :])
        depth_shift = lateral_shift = 0.
        shape = 1.
        for j, count in enumerate(counts):
            if count == 1:
                continue
            step = vectors[:, j]
            lateral_step = (lateral @ xp.asarray(step[:2]))[:, None, None, None, None]
            depth_step = -step[2]
            z = 1j * (slope*depth_step - lateral_step)
            reverse_axis = z.real > 0
            # Move the origin to the least attenuated end of each path's repeat.
            # Physical anchored fields are used before taking the depth exponential.
            depth_shift = depth_shift + xp.where(reverse_axis, (count-1)*depth_step, 0.)
            lateral_shift = lateral_shift + xp.where(reverse_axis, (count-1)*lateral_step, 0.)
            increment = xp.where(reverse_axis, -z, z)
            if explicit_repeat:
                axis_sum = xp.zeros_like(increment)
                block = max(1, self.trial_workspace_bytes // (32 * increment.size))
                for first in range(0, count, block):
                    copies = xp.arange(first, min(first + block, count))
                    axis_sum += xp.exp(increment[..., None] * copies).sum(axis=-1)
            else:
                axis_sum = _attenuated_repeat(xp, increment, count)
            shape = shape * axis_sum
        tensors = xp.asarray(contrasts) * xp.asarray(occupancy[:, None, None])
        if cell is not None:
            center, edges = cell
            center_xy = (lateral @ xp.asarray(center[:2]))[:, None, None, None, None]
            common = 1j*(slope*(-center[2] + depth_shift - anchor) - center_xy - lateral_shift)
            edge_xy = (lateral @ xp.asarray(edges[:2]))[:, None, None, None, None, :]
            site_xy = (lateral @ xp.asarray(positions[:, :2]).T)[:, None, None, None, None, :]
            phase = _uniform_phase(xp, slope, common, edge_xy, -xp.asarray(edges[2]),
                                   site_xy, -xp.asarray(positions[:, 2]))
            form = xp.einsum("rbauvs,sij->rbauvij", phase, tensors)
        elif centered is None:
            site_lateral = lateral @ xp.asarray(positions[:, :2]).T
            distance = xp.asarray(-positions[:, 2]) + (depth_shift - anchor)[..., None]
            phase = xp.exp(1j * (slope[..., None] * distance
                                - site_lateral[:, None, None, None, None, :]
                                - xp.asarray(lateral_shift)[..., None]))
            form = xp.einsum("rbauvs,sij->rbauvij", phase, tensors)
        else:
            offsets, total = centered
            local_xy = lateral @ xp.asarray(offsets[:, :2]).T
            delta = 1j * (-slope[..., None] * xp.asarray(offsets[:, 2])
                          - local_xy[:, None, None, None, None, :])
            form = xp.asarray(total) + xp.einsum("rbauvs,sij->rbauvij", _complex_expm1(xp, delta), tensors)
            common = lateral @ xp.asarray(positions[0, :2])
            phase = xp.exp(1j * (slope*(-positions[0, 2] + depth_shift - anchor)
                                - common[:, None, None, None, None] - lateral_shift))
            form *= phase[..., None, None]
        return xp.einsum("...i,...ij,...j->...", rev, form, inc) * shape

    def probe(self, layer, contrast=1., *, depth_A=None, weights=None):
        """Mean power for independent depth probes in both incident and exit channels.

        Uniform depth in a finite layer uses analytic four-path Gram
        integration. A separate supplied depth grid and nonnegative masses use
        explicit Jones evaluation. Returned power is in electron² per probe.
        """
        index = next((i for i, medium in enumerate(self.stack.layers) if medium.name == layer), None)
        if index is None:
            raise ValueError(f"unknown optical layer {layer!r}")
        if depth_A is not None:
            depths = np.atleast_1d(real_array(depth_A, "depth_A"))
            masses = np.ones(len(depths)) if weights is None else real_array(weights, "weights")
            if depths.ndim != 1 or not len(depths) or masses.shape != depths.shape or np.any(masses < 0) or not np.isfinite(masses.sum()) or masses.sum() <= 0:
                raise ValueError("depth nodes need a nonempty vector with positive total mass")
            masses = masses / masses.sum()
        elif weights is not None or not 0 < index < len(self.stack.layers) - 1:
            raise ValueError("uniform probe requires a finite host layer; use explicit depths for a half-space")
        source = ScatteringRegion(layer, [[0, 0, 0]], [contrast])
        with self.backend.context():
            xp = self.backend.xp
            tensor = xp.asarray(source.contrast[0])
            if depth_A is not None:
                incident, reverse = self._fields(layer, depths, paths=False)
                amplitudes = xp.einsum("srbq,qp,sap->srba", reverse, tensor, incident)
                result = xp.einsum("s,srba->rba", xp.asarray(masses), abs(amplitudes)**2)
            else:
                result = self._uniform_probe(layer, index, tensor)
            return xp.where(xp.asarray(self.valid)[:, None, None], result, xp.nan)

    def _uniform_probe(self, layer, index, tensor):
        xp = self.backend.xp
        top, bottom = self.stack.interface_depth_A[index-1:index+1]
        fields_in, fields_rev = self._fields(layer, np.array([top, bottom]), paths=True)
        incidence = xp.stack([fields_in[0, :, 0], fields_in[1, :, 1]], axis=-2)
        exit_field = xp.stack([fields_rev[0, :, :, 0], fields_rev[1, :, :, 1]], axis=-2)
        amplitude = xp.einsum("rbuq,qp,avp->rbauv", exit_field, tensor, incidence).reshape(len(self.valid), 2, 2, 4)
        in_rate = 1j * (bottom - top) * xp.stack([m.depth_wave_number_Ainv[..., index] for m in self._modes_in])
        out_rate = 1j * (bottom - top) * xp.stack([m.depth_wave_number_Ainv[..., index] for m in self._modes_rev], axis=-1)
        zeros = xp.asarray([0, 1])
        start = out_rate[:, :, None, None, None] * zeros[None, None, None, :, None] + in_rate[None, None, :, None, None] * zeros[None, None, None, None, :]
        stop = out_rate[:, :, None, None, None] * (1 - zeros[None, None, None, :, None]) + in_rate[None, None, :, None, None] * (1 - zeros[None, None, None, None, :])
        start, stop = [item.reshape(len(self.valid), 2, 2, 4) for item in (start, stop)]
        gram = _mean_exponential(start[..., :, None] + start[..., None, :].conj(), stop[..., :, None] + stop[..., None, :].conj(), xp)
        return xp.einsum("...i,...ij,...j->...", amplitude, gram, amplitude.conj()).real


def _layered_center_support(geometry):
    illuminated = geometry.illuminated.values & (geometry.k_out_unit.values[..., 2] > 0)
    support = illuminated & geometry.roi.values
    return illuminated, support, support & geometry.detector_active.values


def layered_panel(
    stack, energies_eV, beam, panel, members, *, weights=None, roi=None,
    analyzer_weights=(1., 1.), analyzer_basis=None, backend="numpy", device=None, ray_block=256, return_xarray=True,
    recipe="direct", trial_workspace_bytes=256 * 2**20, recipe_registry=None,
):
    """Evaluate grazing diffraction on fixed physical pixels and ordered energies.

    Members are independent domain populations, each a ScatteringRegion or
    a coherent sequence of regions. A callable can supply members per eV.
    All sites use the common laboratory origin. Fixed lab Jones fields or
    coherencies come from Beam. Stack reflectivity is reported separately.
    """
    import json

    from .backends import resolve_backend
    from .detector import DetectorPanel
    from .experiments import Beam
    from .polarization import analyzer_weights as validate_analyzer

    if not isinstance(stack, LayerStack) or not isinstance(beam, Beam) or not isinstance(panel, DetectorPanel):
        raise TypeError("stack, beam and panel must use their public types")
    _validate_recipe(recipe, trial_workspace_bytes)
    if recipe_registry is not None and recipe != "auto":
        raise ValueError("recipe_registry requires recipe='auto'")
    if beam.k_in[2] >= 0:
        raise ValueError("a layered panel requires downward incidence")
    if isinstance(ray_block, (bool, np.bool_)) or not isinstance(ray_block, (int, np.integer)) or ray_block < 1:
        raise ValueError("ray_block must be a positive integer")
    transmission = validate_analyzer(analyzer_weights)
    selection = analyzer_reference(analyzer_basis)
    geometry = panel.geometry(beam, energies_eV, roi=roi)
    rays = geometry.k_out_unit.values.reshape(-1, 3)
    outgoing, analyzer_attrs = outgoing_analyzers(beam.k_in, rays, selection, default="surface")
    illuminated, support, live_mask = _layered_center_support(geometry)
    field = beam.fields([0.])
    density = beam.coherencies
    n_fields = len(density) if field is None else len(field)
    medium = resolve_backend(backend, device)
    xp = medium.xp
    energy = geometry.energy_eV.values
    base_members = None if callable(members) else tuple(members)
    routes = {}
    incidents = {}
    reflectivity = {}
    remaining = Counter(energy)
    with medium.context():
        analyzer = xp.asarray(transmission)
        all_channels = xp.full((len(energy), len(rays), 2, n_fields), xp.nan)
        specular = xp.empty((len(energy), 2))
        angle_in = np.rad2deg(np.arcsin(np.clip(-beam.k_in[2], 0, 1)))
        for i, energy_eV in enumerate(energy):
            remaining[energy_eV] -= 1
            allowed = np.flatnonzero(support[i].ravel())
            if not len(allowed):
                if energy_eV not in reflectivity:
                    reflectivity[energy_eV] = xp.stack([
                        stack.solve(energy_eV, angle_in, label, backend=backend, device=device).reflectivity
                        for label in "sp"
                    ])
                specular[i] = reflectivity[energy_eV]
                continue
            items = tuple(members(float(energy_eV))) if base_members is None else base_members
            incident = incidents.get(energy_eV)
            for start in range(0, len(allowed), ray_block):
                subset = allowed[start:start+ray_block]
                if incident is None:
                    solver = incident = LayeredScattering(
                        stack, energy_eV, beam.k_in, rays[subset], backend=backend, device=device,
                        recipe=recipe, trial_workspace_bytes=trial_workspace_bytes, recipe_registry=recipe_registry,
                    )
                    if remaining[energy_eV]:
                        incidents[energy_eV] = incident
                    reflectivity[energy_eV] = xp.stack([mode.reflectivity for mode in solver._modes_in])
                else:
                    solver = incident._with_rays(rays[subset])
                all_channels[i, xp.asarray(subset)] = solver.population(
                    items, weights=weights, fields=field, coherency=density, analyzer_basis=selection,
                )
                for route, count in solver.population_recipes.items():
                    routes[route] = routes.get(route, 0) + count
            specular[i] = reflectivity[energy_eV]
            if not remaining[energy_eV]:
                incidents.pop(energy_eV, None)
        analyzed = all_channels.reshape((*live_mask.shape, 2, n_fields))
        total = xp.einsum("...ab,a->...b", analyzed, analyzer)
        live = xp.asarray(live_mask)
        raw = xp.where(live[..., None], total, xp.nan)
        if np.any(support & ~live_mask):
            analyzed = xp.where(live[..., None, None], analyzed, xp.nan)
        angle = xp.asarray(geometry.solid_angle_sr.values)
        dims = ("scan", "v", "u")
        variables = {
            "valid": (dims, live, {}),
            "support": (dims, xp.asarray(support), {}),
            "illuminated": (dims, xp.asarray(illuminated), {}),
            "detector_active": (("v", "u"), xp.asarray(geometry.detector_active.values), {}),
            "roi": (("v", "u"), xp.asarray(geometry.roi.values), {}),
            "solid_angle_sr": (("v", "u"), angle, {"units": "sr"}),
            "analyzer_basis_xyz": (("v", "u", "analyzer", "xyz"),
                                   xp.asarray(outgoing.reshape((*panel.shape, 2, 3))), analyzer_attrs),
            "incoming_basis_xyz": (("incoming_basis", "xyz"), xp.asarray(_surface_basis(beam.k_in)), {"second_axis": "k_in cross s"}),
            "I_analyzed": (dims + ("analyzer", "incident"), analyzed, {"units": "electron^2"}),
            "I_raw": (dims + ("incident",), raw, {"units": "electron^2"}),
            "I_pixel_solid_angle": (dims + ("incident",), raw * angle[..., None], {"units": "electron^2 sr"}),
            "reflectivity": (("scan", "incoming_basis"), specular, {"units": "1"}),
        }
        if np.any(support & ~live_mask):
            variables["I_psf_input"] = (dims + ("incident",), total, {"units": "electron^2"})
        if density is not None:
            variables["incident_coherency_xyz"] = (
                ("incident", "cartesian_out", "cartesian_in"), xp.asarray(density), {"frame": "laboratory"},
            )
        medium.synchronize()
    ambient = np.sqrt(stack.layers[0].permittivity(energy)[..., 0].real)
    coordinates = {name: (value.dims, value.values, dict(value.attrs)) for name, value in geometry.coords.items()}
    for name in ("q_lab_xyz", "q_lab_corners_xyz", "q_z", "q_parallel"):
        dimensions, values, attrs = coordinates[name]
        corrected = values * ambient.reshape((len(ambient),) + (1,)*(values.ndim - 1))
        coordinates[name] = (dimensions, corrected, attrs)
    coordinates.update(analyzer=["s", "p"], incoming_basis=["s", "p"], incident=np.arange(n_fields))
    coordinates["analyzer_transmission"] = ("analyzer", transmission)
    if field is not None:
        coordinates["incident_jones_xyz"] = (("incident", "xyz"), field)
    else:
        coordinates.update(cartesian_out=["x", "y", "z"], cartesian_in=["x", "y", "z"])
    result = DiffractionResult(variables, coordinates, json.dumps({
        "schema_version": 1, "solver": "dwba", "observable": "fixed_panel", "backend": backend,
        "interface_depth_A": stack.interface_depth_A.tolist(), "layer_names": [item.name for item in stack.layers],
        "contrast": "explicit reduced electron contrast above the propagation background",
        "requested_recipe": recipe, "executed_group_tiles": routes,
    }), medium)
    return result.to_xarray() if return_xarray else result
