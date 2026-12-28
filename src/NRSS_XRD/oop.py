"""Layered scattering from signed inverse poles and independent specimen spins."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.integrate import quad

from .azimuth import _rotations
from .backends import resolve_backend
from .conventions import frozen, real_array
from .cuda_memory import cuda_allocation_failure
from .layered_scattering import (
    LayeredScattering, ScatteringRegion, _array_identity, _attenuated_repeat, _complex_expm1, _surface_basis,
)
from .optics import atomic_f0
from .polarization import coherency_matrices, outgoing_analyzers, polarization_vectors
from .qualification import recipe_scope, stable_digest
from .qualified_recipes import read_workflow_recipe
from .texture import Texture


@dataclass(frozen=True, slots=True, eq=False)
class OOPRule:
    """Ordered inverse poles and a uniform finite rule for specimen +Z spins.

    Use inverse-pole vectors in crystal Cartesian coordinates. The datum
    fixes the zero of the inner spin. The positive node measure can be
    multiplied by different per-steradian densities before normalizing.
    """

    poles: np.ndarray
    rotations: np.ndarray
    spin_rad: np.ndarray
    node_measure: np.ndarray

    @classmethod
    def finite(cls, poles, spin_rad, *, crystal_datum=(1., 0., 0.), node_measure=None):
        poles = real_array(poles, "poles")
        spin = real_array(spin_rad, "spin_rad")
        if poles.ndim != 2 or poles.shape[1] != 3 or not len(poles):
            raise ValueError("poles must have shape (pole, 3)")
        if spin.ndim != 1 or not len(spin):
            raise ValueError("spin_rad must be an ordered angle vector")
        measure = np.ones(len(poles)) if node_measure is None else real_array(node_measure, "node_measure")
        if measure.shape != (len(poles),) or np.any(measure < 0) or measure.sum() <= 0:
            raise ValueError("node_measure must carry positive finite total mass")
        parent = Texture.from_inverse_poles(poles, roll_deg=[0.], crystal_datum=crystal_datum)
        return cls(frozen(parent.rotations[:, 2, :]), parent.rotations, frozen(spin), frozen(measure))

    @classmethod
    def solid_angle(cls, beta_max_deg, beta_nodes, gamma_nodes, spin_nodes, *,
                    crystal_datum=(1., 0., 0.), gamma_shift=0., spin_shift=0., _panels=None):
        """Generate a Gauss rule in cos(beta) and periodic rules in gamma and spin."""
        if not 0 < beta_max_deg <= 180 or any(type(n) is not int or n < 1 for n in
                                              (beta_nodes, gamma_nodes, spin_nodes)):
            raise ValueError("give a nonempty spherical cap and positive angular orders")
        x, measure = np.polynomial.legendre.leggauss(beta_nodes)
        bounds = (0., beta_max_deg) if _panels is None else _panels
        edges = 2*np.sin(np.deg2rad(bounds)/2)**2
        span = np.diff(edges)/2
        centers = (edges[:-1] + edges[1:])/2
        complement = (centers[:, None] + span[:, None]*x).ravel()
        gamma = 2*np.pi*(np.arange(gamma_nodes)+gamma_shift)/gamma_nodes
        sin_beta = np.sqrt(complement*(2-complement))[:, None]
        cos_beta = np.broadcast_to((1-complement)[:, None], (len(complement), gamma_nodes))
        poles = np.stack([sin_beta*np.cos(gamma), sin_beta*np.sin(gamma), cos_beta], axis=-1)
        spin = 2*np.pi*(np.arange(spin_nodes)+spin_shift)/spin_nodes
        return cls.finite(poles.reshape(-1, 3), spin, crystal_datum=crystal_datum,
                          node_measure=np.repeat((span[:, None]*measure).ravel()*2*np.pi/gamma_nodes, gamma_nodes))

    def density_weights(self, sigma_deg, cos_2gamma=0., sin_2gamma=0.):
        """Normalized row masses for Gaussian tilt and conditional second harmonics."""
        sigma, c, s = np.broadcast_arrays(*(real_array(x, name) for x, name in (
            (sigma_deg, "sigma_deg"), (cos_2gamma, "cos_2gamma"), (sin_2gamma, "sin_2gamma"),
        )))
        if sigma.ndim > 1 or np.any(sigma <= 0) or np.any(np.hypot(c, s) > 1+8*np.finfo(float).eps):
            raise ValueError("each tilt width must be positive and the conditional density nonnegative")
        beta = np.rad2deg(np.arctan2(np.linalg.norm(self.poles[:, :2], axis=1), self.poles[:, 2]))
        gamma = np.arctan2(self.poles[:, 1], self.poles[:, 0])
        sigma, c, s = (np.atleast_1d(x)[:, None] for x in (sigma, c, s))
        exponent = -.5*(beta/sigma)**2
        mass = self.node_measure*np.exp(exponent-exponent.max(axis=1, keepdims=True))
        mass *= np.maximum(0., 1+c*np.cos(2*gamma)+s*np.sin(2*gamma))
        return _rows(mass, len(beta))


@dataclass(frozen=True, slots=True)
class OOPConvergence:
    """Finite caps for a continuous Gaussian tilt and conditional harmonic spin model."""

    beta_max_deg: float
    orders: tuple = (16, 32, 65)
    relative_tolerance: float = 1e-9
    gamma_shift: float = 0.
    spin_shift: float = 0.
    crystal_datum: tuple = (1., 0., 0.)

    def __post_init__(self):
        if (not 0 < self.beta_max_deg <= 180 or len(self.orders) != 3
                or any(type(n) is not int or n < 1 for n in self.orders)
                or not np.isfinite(self.relative_tolerance) or self.relative_tolerance <= 0
                or not np.isfinite([self.gamma_shift, self.spin_shift]).all()):
            raise ValueError("give finite angular bounds, shifts, orders and tolerance")
        object.__setattr__(self, "orders", tuple(self.orders))
        object.__setattr__(self, "crystal_datum", tuple(self.crystal_datum))

    def _panels(self, values):
        if values is None or values[:, 0].min() >= self.beta_max_deg/12:
            return (0., self.beta_max_deg)
        narrow, broad = values[:, 0].min(), values[:, 0].max()
        limit = max(8., np.sqrt(-2*(np.log(self.relative_tolerance) - np.log(100.))))
        end = min(self.beta_max_deg, limit*broad)
        if not end > 0 or not np.isfinite(end):
            raise OOPConvergenceError("angular support is below representable width")
        edge = min(4*narrow, end)
        panels = [0., edge]
        while panels[-1] < end:
            panels.append(min(2*panels[-1], end))
            if len(panels) > 65:
                raise OOPConvergenceError("angular support exhausted the 64-panel width budget")
        return tuple(panels)

    def rules(self, *, _panels=None):
        b, g, s = self.orders
        caps = (("beta", (b+4, g, s), 0., 0.), ("gamma", (b, g+5, s), .37, 0.),
                ("spin", (b, g, s+8), 0., .61), ("all", (b+4, g+5, s+8), .37, .61))
        rows = (("reference", self.orders, 0., 0.), *caps)
        return tuple((label, OOPRule.solid_angle(self.beta_max_deg, *orders, crystal_datum=self.crystal_datum,
                                                gamma_shift=self.gamma_shift+gs, spin_shift=self.spin_shift+ss,
                                                _panels=_panels))
                     for label, orders, gs, ss in rows)


class OOPConvergenceError(ArithmeticError):
    """At least one independent angular comparison exceeded the allowed error."""

    def __init__(self, message):
        super().__init__(message)


def _check_angular(results, tolerance):
    reference = results[0][1].power
    active = np.isfinite(reference)
    peak = np.max(np.where(active, abs(reference), 0.), axis=2, keepdims=True)
    peaked = np.where(peak > 0, peak, 1.)
    residuals = {}
    for label, result in results[1:]:
        if not np.array_equal(np.isfinite(result.power), active):
            raise OOPConvergenceError(f"{label} changed the resolved outgoing support")
        # A finite polarization contraction can leak roundoff amplitude into
        # the orthogonal analyzer at the same ray and for the same incident state.
        # Compare powers normally outside that local amplitude error bound.
        local = np.where(active, np.maximum(abs(reference), abs(result.power)), 0.)
        floor = (64*np.finfo(reference.dtype).eps)**2 * local.sum(axis=-2, keepdims=True)
        dark = local <= floor
        residual = np.where(active & ~dark, abs(result.power-reference), 0.)
        maximum = float(np.max(residual/peaked))
        weak = active & (abs(reference) < 1e-7*peak)
        relative = np.divide(residual, abs(reference), out=np.zeros_like(reference),
                             where=active & ~weak & (reference != 0.))
        if (maximum > tolerance or np.any(relative > 1e-7) or np.any((peak == 0.) & (residual > 0.))
                or np.any(weak & ((residual > 1e-8) | (residual > 1e-11*peak)))):
            failing = (residual/peaked > tolerance) | (relative > 1e-7)
            failing |= (peak == 0.) & (residual > 0.)
            failing |= weak & ((residual > 1e-8) | (residual > 1e-11*peak))
            row, energy, ray, analyzer, state = np.argwhere(failing)[0]
            raise OOPConvergenceError(f"{label} angular cap unresolved for row {row}, energy {energy}, "
                                      f"ray {ray}, analyzer {analyzer}, incident {state}; "
                                      f"scaled residual {maximum:.8g}")
        residuals[label] = maximum
    return residuals


def _rows(weights, size):
    value = np.atleast_2d(real_array(weights, "pole weights"))
    if value.ndim != 2 or value.shape[1] != size or not len(value) or np.any(value < 0):
        raise ValueError("pole weights must give nonnegative ordered rows")
    mass = value.sum(axis=1, keepdims=True)
    if np.any(~np.isfinite(mass) | (mass <= 0)):
        raise ValueError("each pole weight row needs positive finite mass")
    return value/mass


def _orient(region, rotation):
    placed = ScatteringRegion(
        region.layer, region._offsets, region._contrast, rotation=rotation, origin_A=region.origin_A,
        occupancy=region._occupancy, elastic_terms=dict(region._elastic_terms),
        elastic_reference_Ainv=region._elastic_reference, uniform_cell=region.uniform_cell,
    )
    object.__setattr__(placed, "rotation", frozen(rotation @ region.rotation))
    object.__setattr__(placed, "domain", region.domain)
    return placed


def _nested_paths(plan, regions, poses, spin):
    xp = plan.backend.xp
    result = []
    for pose in poses:
        paths = None
        for region in regions:
            azimuth = plan.prepare_azimuth(_orient(region, pose))
            inc = xp.asarray(np.eye(2)[None, :, :])
            rev = xp.broadcast_to(xp.eye(2), (len(plan.valid), 2, 2))
            _, current, _, _ = azimuth._exact(
                plan, spin, xp.full((len(plan.valid), len(spin)), 1/len(spin)), region.domain, (inc, rev), True,
            )
            paths = current if paths is None else paths+current
        result.append(paths.swapaxes(0, 1))
    return xp.stack(result)


def _repeat_shapes(plan, region, poses, spins, lateral):
    xp = plan.backend.xp
    domain = region.domain
    if domain is None or domain.copies == 1:
        return 1.
    steps = poses @ region.rotation @ domain.repeat_vectors_A
    order = tuple(layer.name for layer in plan.stack.layers).index(region.layer)
    sign = xp.asarray([1., -1.])
    hi = xp.stack([mode.depth_wave_number_Ainv[..., order] for mode in plan._modes_in])
    ho = xp.stack([mode.depth_wave_number_Ainv[:, order] for mode in plan._modes_rev], axis=1)
    slope = (ho[:, :, None, None, None]*sign[None, None, None, :, None]
             + hi[None, None, :, None, None]*sign[None, None, None, None, :])
    ends = -steps[:, 2, :]*(domain.repeats-1)
    if np.max(abs(ends).sum(axis=-1))*(float(abs(hi.imag).max())+float(abs(ho.imag).max())) > 32:
        return None
    shape = 1.
    for i, count in enumerate(domain.repeats):
        if count == 1:
            continue
        z = xp.asarray(steps[:, 2, i])[:, None, None, None, None, None, None]*slope
        xy = xp.asarray(np.einsum("mij,pj->pmi", spins[:, :2], steps[:, :, i]))
        phase = (xy @ lateral.T)[..., None, None, None, None]
        exponent = -1j*(phase+z)
        flip = exponent.real > 0
        shape = shape * xp.exp(xp.where(flip, (count-1)*exponent, 0.))
        shape = shape * _attenuated_repeat(xp, xp.where(flip, -exponent, exponent), int(count))
    return shape


def _blocked_cell_paths(plan, regions, poses, spin, *, blocked):
    """Evaluate spin-dependent cell factors in native population tiles."""
    from .experiments import Beam
    from .spectral_batch import SpectralBatch

    xp = plan.backend.xp
    rotations = (_rotations(spin)[None] @ poses[:, None]).reshape(-1, 3, 3)
    groups = [tuple(_orient(region, rotation) for region in regions) for rotation in rotations]
    beam = Beam(plan.k_in, fields=plan.incoming_basis[0])
    pose_block = len(groups) if blocked else len(spin)
    batch = SpectralBatch(plan.backend, plan.stack, [plan.energy_eV], [plan.k_in], [groups],
                          np.ones(len(groups)), [beam], plan.k_out, None, pose_block=pose_block,
                          workspace_bytes=plan.trial_workspace_bytes)
    _, paths = batch.evaluate(return_paths=True)
    result = xp.stack([paths[i][0] for i in range(len(groups))])
    return result.reshape(len(poses), len(spin), *result.shape[1:])


def _uniform_pole_paths(plan, region, poses, rotations, lateral):
    """Use fixed-pole field samples and a spin-dependent uniform-cell factor."""
    xp = plan.backend.xp
    cell = region.uniform_cell
    name = region.layer
    index = tuple(layer.name for layer in plan.stack.layers).index(name)
    for pose in poses:
        _orient(region, pose)._cell_geometry(plan.stack)
    sign = xp.asarray([1., -1.])
    hi = xp.stack([mode.depth_wave_number_Ainv[..., index] for mode in plan._modes_in])
    ho = xp.stack([mode.depth_wave_number_Ainv[:, index] for mode in plan._modes_rev], axis=1)
    slope = (ho[:, :, None, None, None]*sign[None, None, None, :, None]
             + hi[None, None, :, None, None]*sign[None, None, None, None, :])
    smallest, greatest = np.linalg.svd(cell.edges_A, compute_uv=False)[[2, 0]]
    # Use the fully anchored site-volume difference for strong attenuation or
    # near-zero momentum, where separate subtraction can lose the signal.
    norm = (lateral*lateral).sum(axis=-1)[:, None, None, None, None]
    if float(abs(slope.imag).max())*greatest > 8. or float((norm+abs(slope)**2).min())*smallest**2 < .0025:
        return None
    spin_pose = rotations[None] @ poses[:, None]
    body = spin_pose @ region.rotation
    center = region.rotation @ cell.center_A
    if region.domain is not None:
        center = center + region.rotation @ region.domain.origin_A
    xyz = spin_pose @ center + region.origin_A
    incident, reverse = plan._fields(name, -xyz[:, 0, 2], paths=True)
    edges = body @ cell.edges_A
    edge_xy = xp.einsum("rj,pmjk->pmrk", lateral, xp.asarray(edges[..., :2, :]))
    phase_xy = xp.asarray(xyz[..., :2]) @ lateral.T
    factor = xp.exp(-1j*phase_xy)[..., None, None, None, None]
    for axis in range(3):
        depth = xp.asarray(-edges[..., 2, axis])[:, :, None, None, None, None, None]
        exponent = 1j*(slope*depth-edge_xy[..., axis, None, None, None, None])
        end = xp.where(exponent.real > 0, -exponent, exponent)
        safe = xp.where(end == 0, 1., end)
        mean = xp.where(end == 0, 1., _complex_expm1(xp, end)/safe)*xp.exp(-.5*end)
        factor = factor*mean
    pose = xp.asarray(spin_pose)
    mass = (region._contrast*region._occupancy[:, None, None]).sum(axis=0)
    tensor = pose @ xp.asarray(mass) @ pose.swapaxes(-1, -2)
    background = xp.einsum("prbui,pmij,pavj->pmrbauv", reverse, tensor, incident, optimize=True)
    if region._elastic_terms:
        q = np.linalg.norm(plan.q_lab_Ainv, axis=1)
        response = sum((weight @ region._occupancy)*(atomic_f0(element, q)-atomic_f0(element, region._elastic_reference))
                       for element, weight in region._elastic_terms)
        overlap = xp.einsum("prbui,pavi->prbauv", reverse, incident)
        background += overlap[:, None]*xp.asarray(response)[None, None, :, None, None, None, None]
    return factor*background


def _blocked_paths(plan, regions, poses, spin, *, harmonic=True):
    # At fixed outer pole the depths are constant under the inner +Z spin.
    # Five modes describe each rotated site tensor. Its phase is evaluated at
    # every supplied spin, before summing sites and coherent propagation paths.
    xp = plan.backend.xp
    lateral = xp.asarray(plan.q_lab_Ainv[:, :2])
    rotations = _rotations(spin)
    if harmonic:
        grid = 2*np.pi*np.arange(5)/5
        rotation = xp.asarray(_rotations(grid))
        modes = np.arange(-2, 3)
        analysis = xp.asarray(np.exp(-1j*np.outer(grid, modes))/5)
        synthesis = xp.asarray(np.exp(1j*np.outer(spin, modes)))
    else:
        rotation = xp.asarray(rotations)
    paths = None
    cells = any(region.uniform_cell is not None for region in regions)
    for region in regions:
        background = None
        if region.uniform_cell is not None:
            background = _uniform_pole_paths(plan, region, poses, rotations, lateral)
            if background is None:
                return _blocked_cell_paths(plan, regions, poses, spin, blocked=harmonic)
        counts = (1, 1, 1) if region.domain is None else region.domain.repeats
        offset = (np.zeros(3) if region.domain is None else region.rotation @ region.domain.origin_A)
        xyz = (region._offsets + offset) @ poses.swapaxes(-1, -2)
        depths = -xyz[..., 2]-region.origin_A[2]
        if region.domain is not None:
            steps = ((poses @ region.rotation) @ region.domain.repeat_vectors_A)[:, 2, :]
            ends = -steps*(counts-1)
            bounds = np.stack([depths.min(axis=1)+np.minimum(ends, 0).sum(axis=1),
                               depths.max(axis=1)+np.maximum(ends, 0).sum(axis=1)])
            plan._incident_fields(region.layer, bounds.ravel(), paths=True)
        incident, reverse = plan._fields(region.layer, depths.ravel(), paths=True)
        incident = incident.reshape(*depths.shape, *incident.shape[1:])
        reverse = reverse.reshape(*depths.shape, *reverse.shape[1:])
        parent = xp.asarray(poses)[:, None]
        factors = parent @ xp.asarray(region._contrast) @ parent.swapaxes(-1, -2)
        factors *= xp.asarray(region._occupancy)[None, :, None, None]
        rotated = rotation[None, None] @ factors[:, :, None] @ rotation.swapaxes(-1, -2)[None, None]
        xy = xp.asarray(np.einsum("mij,psj->pmsi", rotations[:, :2], xyz)+region.origin_A[:2])
        phase = xp.exp(-1j*(xy @ lateral.T))
        shape = _repeat_shapes(plan, region, poses, rotations, lateral)
        if shape is None:
            return _blocked_cell_paths(plan, regions, poses, spin, blocked=harmonic) if cells else None
        if harmonic:
            coefficients = xp.einsum("tm,pstij->psmij", analysis, rotated)
            site = xp.einsum("psrbuq,psnqi,psavi->psnrbauv", reverse, coefficients, incident, optimize=True)
            if region._elastic_terms:
                q = np.linalg.norm(plan.q_lab_Ainv, axis=1)
                isotropic = sum(weight[:, None]*(atomic_f0(element, q)-atomic_f0(element, region._elastic_reference))
                                for element, weight in region._elastic_terms)
                overlap = xp.einsum("psrbuq,psavq->psrbauv", reverse, incident, optimize=True)
                site[:, :, 2] += overlap*xp.asarray(isotropic*region._occupancy[:, None])[None, ..., None, None, None, None]
            phase_by_ray = xp.ascontiguousarray(phase.transpose(0, 3, 1, 2))
            current = xp.zeros((len(poses), len(lateral), len(spin), 16), dtype=xp.complex128)
            for m in range(len(modes)):
                coefficients = xp.ascontiguousarray(site[:, :, m].transpose(0, 2, 1, 3, 4, 5, 6))
                path_tile = phase_by_ray @ coefficients.reshape(len(poses), len(lateral), region.motif_size, 16)
                current += path_tile*synthesis[:, m, None]
            current = current.swapaxes(1, 2).reshape(len(poses), len(spin), len(lateral), 2, 2, 2, 2)
        else:
            current = xp.einsum("psrbuq,psmqi,psavi,pmsr->pmrbauv", reverse, rotated, incident,
                                phase, optimize=True)
        if not harmonic and region._elastic_terms:
            q = np.linalg.norm(plan.q_lab_Ainv, axis=1)
            isotropic = sum(weight[:, None]*(atomic_f0(element, q)-atomic_f0(element, region._elastic_reference))
                            for element, weight in region._elastic_terms)
            current += xp.einsum("psrbuq,psavq,sr,pmsr->pmrbauv", reverse, incident,
                                 xp.asarray(isotropic*region._occupancy[:, None]), phase, optimize=True)
        if background is not None:
            current -= background
        current *= shape
        paths = current if paths is None else paths+current
    return paths


def _form(plan, paths, analyzer):
    xp = plan.backend.xp
    jones = paths.sum(axis=(-1, -2))
    if analyzer is not None and not (isinstance(analyzer, str) and analyzer == "surface"):
        projection, _ = outgoing_analyzers(plan.k_in, plan.k_out, analyzer, default="surface")
        rev = xp.asarray(projection @ plan.outgoing_basis.swapaxes(-1, -2))
        jones = xp.einsum("rab,pmrbi->pmrai", rev, jones)
    return xp.einsum("pmrai,pmraj->praij", jones.conj(), jones)/paths.shape[1]


def _pack_form(xp, forms):
    return xp.stack([forms[..., 0, 0].real, forms[..., 1, 1].real,
                     2*forms[..., 0, 1].real, 2*forms[..., 0, 1].imag], axis=-1)


def _project_density(density):
    return np.stack([density[:, 0, 0].real, density[:, 1, 1].real,
                     density[:, 0, 1].real, density[:, 0, 1].imag], axis=-1)


@dataclass(frozen=True, slots=True, eq=False)
class OOPResult:
    """Native or host powers in (edit, energy, ray, analyzer, incident) order."""

    power: object
    diagnostics: dict


@dataclass(frozen=True, slots=True, eq=False, init=False)
class LayeredPowder:
    """Ordered DWBA ray geometry and one coherent motif group per energy.

    Supply a single region or a callable returning a region or coherent
    group per eV. The laboratory position of every region origin stays
    fixed. Pole and specimen rotations act on sites, tensors and the local
    finite domain as a unit. All powers are in electron squared.
    """

    stack: object
    beam: object
    energies: np.ndarray
    rays: np.ndarray
    analyzer: object
    backend: object
    live: np.ndarray
    regions: tuple
    workspace_bytes: int
    pole_block: int
    blocked_pole_block: int

    def __init__(self, stack, energies_eV, beam, rays, regions, *, analyzer_basis=None, backend="numpy",
                 device=None, workspace_bytes=256*2**20, pole_block=8, blocked_pole_block=None):
        from .polarization import analyzer_reference

        energies = frozen(real_array(energies_eV, "energies_eV"))
        directions = frozen(real_array(rays, "rays"))
        if energies.ndim != 1 or not len(energies) or np.any(energies <= 0):
            raise ValueError("energies_eV must contain ordered positive photon energies")
        if (directions.ndim != 2 or directions.shape[1] != 3 or not len(directions)
                or not np.allclose(np.linalg.norm(directions, axis=-1), 1., atol=1e-12, rtol=0.)):
            raise ValueError("rays must contain outgoing unit vectors")
        if blocked_pole_block is None:
            blocked_pole_block = pole_block
        if any(type(n) is not int or n <= 0 for n in (workspace_bytes, pole_block, blocked_pole_block)):
            raise ValueError("pole widths and workspace_bytes must be positive integers")
        population = []
        for energy in energies:
            groups = regions(float(energy)) if callable(regions) else regions
            members = (groups,) if isinstance(groups, ScatteringRegion) else tuple(groups)
            if not members or not all(isinstance(r, ScatteringRegion) for r in members):
                raise ValueError("provide a nonempty coherent ScatteringRegion group at each energy")
            population.append(members)
        attributes = dict(stack=stack, beam=beam, energies=energies, rays=directions,
                          workspace_bytes=workspace_bytes, pole_block=pole_block, blocked_pole_block=blocked_pole_block,
                          analyzer=analyzer_reference(analyzer_basis), backend=resolve_backend(backend, device),
                          live=frozen(directions[:, 2] > 0), regions=tuple(population))
        for name, value in attributes.items():
            object.__setattr__(self, name, value)

    def _incident(self, fields, coherency):
        if (fields is None) == (coherency is None):
            raise ValueError("give fields or coherency in the laboratory frame")
        basis = _surface_basis(self.beam.k_in)
        if fields is not None:
            jones = polarization_vectors(self.beam.k_in, fields) @ basis.T
            return jones[..., None]*jones[:, None, :].conj()
        return basis @ coherency_matrices(self.beam.k_in, coherency) @ basis.T

    def _scope(self, family, rule, weights, density, return_host, *, mode="finite"):
        geometry = dict(energies=_array_identity(self.energies), incidence=_array_identity(self.beam.k_in),
                        rays=_array_identity(self.rays), poles=_array_identity(rule.rotations),
                        spin=_array_identity(rule.spin_rad), measure=_array_identity(rule.node_measure),
                        pole_block=self.pole_block, blocked_pole_block=self.blocked_pole_block,
                        host=return_host, mode=mode)
        analyzer = self.analyzer if isinstance(self.analyzer, str) or self.analyzer is None else _array_identity(self.analyzer)
        response = []
        for energy, regions in zip(self.energies, self.regions, strict=True):
            response.append(dict(
                layers=[(layer.name, layer.thickness_nm, _array_identity(layer.permittivity(energy)))
                        for layer in self.stack.layers],
                regions=[(r.layer, _array_identity(r._positions), _array_identity(r._contrast),
                          _array_identity(r.origin_A), _array_identity(r._occupancy), r._domain_identity(),
                          r._elastic_reference, [(k, _array_identity(w)) for k, w in r._elastic_terms],
                          *((r._cell_identity(),) if r.uniform_cell is not None else ())) for r in regions],
            ))
        return recipe_scope(self.backend.name, dict(device=self.backend.device, precision="complex128",
                                                  workspace_bytes=self.workspace_bytes, phase_cache=False), family,
                            stable_digest(geometry), stable_digest(dict(layers=response, analyzer=analyzer,
                                weights=_array_identity(weights), density=_array_identity(density))))

    def _forms(self, rule, recipe):
        backend = self.backend
        xp = backend.xp
        n = int(self.live.sum())
        forms = xp.empty((len(rule.poles), len(self.energies), n, 2, 2, 2), dtype=xp.complex128)
        actual, evaluations = recipe, 0
        widths = []
        slots = {}
        if not n:
            return forms, "no outgoing support", 0, widths
        for e, (energy, regions) in enumerate(zip(self.energies, self.regions, strict=True)):
            key = (float(energy), tuple(id(region) for region in regions))
            if key in slots:
                index, width = slots[key]
                forms[:, e] = forms[:, index]
                widths.append(width)
                continue
            plan = LayeredScattering(self.stack, energy, self.beam.k_in, self.rays[self.live], backend=backend.name,
                                     device=backend.device, trial_workspace_bytes=self.workspace_bytes)
            sites = max(r.motif_size for r in regions)
            per_pole = 16*n*(128*sites + (24+sites)*len(rule.spin_rad))
            if recipe == "oop_nested":
                per_pole += 16*sites*len(rule.spin_rad)*16
            width = self.pole_block if recipe == "oop_nested" else self.blocked_pole_block
            block = min(width, self.workspace_bytes//per_pole)
            if block < 1:
                actual, block = "oop_nested", 1
            widths.append(min(block, len(rule.poles)))
            slots[key] = (e, widths[-1])
            for start in range(0, len(rule.poles), block):
                piece = slice(start, start+block)
                poses = rule.rotations[piece]
                paths = (_blocked_paths(plan, regions, poses, rule.spin_rad, harmonic=actual == "oop_blocked")
                         if self.workspace_bytes >= per_pole else None)
                if paths is None:
                    paths = _nested_paths(plan, regions, poses, rule.spin_rad)
                    actual = "oop_nested"
                forms[piece, e] = _form(plan, paths, self.analyzer)
                evaluations += len(poses)*len(rule.spin_rad)*n
        return forms, actual, evaluations, widths

    def _output(self, power, return_host):
        backend = self.backend
        xp = backend.xp
        if not self.live.all():
            output = xp.full((*power.shape[:2], len(self.live), *power.shape[3:]), xp.nan)
            output[:, :, self.live] = power
            power = output
        backend.synchronize()
        return backend.to_host(power) if return_host else power

    def run(self, rule, weights, *, fields=None, coherency=None, recipe="auto", recipe_registry=None, return_host=True):
        """Evaluate finite pole/spin nodes and normalized pole rows from a cold request."""
        density = self._incident(fields, coherency)
        w = _rows(weights, len(rule.poles))
        backend = self.backend
        xp = backend.xp
        with backend.context():
            chosen = recipe
            if recipe == "auto":
                scope = None if recipe_registry is None else self._scope("O1", rule, w, density, return_host)
                chosen = read_workflow_recipe(recipe_registry, scope, allowed={"oop_blocked"}, default="oop_nested",
                                              medium=backend, tuning={}, cuda_family="O1")
            if chosen not in ("oop_nested", "oop_blocked"):
                raise ValueError("unknown one-request powder recipe")
            try:
                forms, route, evaluated, widths = self._forms(rule, chosen)
            except Exception as error:
                if recipe != "auto" or chosen != "oop_blocked" or not cuda_allocation_failure(backend, error):
                    raise
                route = None
            if route is None:
                forms, route, evaluated, widths = self._forms(rule, "oop_nested")
            raw = xp.einsum("dp,peraji,sij->deras", xp.asarray(w), forms, xp.asarray(density), optimize=True)
            peak = float(xp.max(abs(raw.real))) if raw.size else 0.
            imag = float(xp.max(abs(raw.imag)))/(peak or 1.) if raw.size else 0.
            value = self._output(xp.maximum(raw.real, 0.), return_host)
            return OOPResult(value, dict(executed=route, ray_pose_evaluations=evaluated, effective_pole_blocks=widths,
                                         imaginary_peak=imag,
                                         angular_measure="finite", orientation_mass=w.sum(axis=1).tolist()))

    def continuous_scope(self, family, convergence, parameters, density, *, return_host=True, rule=None):
        values = _parameters(parameters)
        panels = convergence._panels(values)
        if rule is None:
            rule = convergence.rules(_panels=panels)[0][1]
        return self._scope(family, rule, _density_rows(rule, values), density, return_host,
                           mode=("continuous", convergence.relative_tolerance, convergence.orders,
                                 convergence.beta_max_deg, convergence.crystal_datum,
                                 convergence.gamma_shift, convergence.spin_shift, panels, "support-checked-v1"))

    def run_continuous(self, convergence, parameters, *, fields=None, coherency=None, recipe="auto",
                       recipe_registry=None):
        """Resolve continuous shaped powder. Parameters have columns sigma_deg, cos(2γ), sin(2γ)."""
        density = self._incident(fields, coherency)
        values = _parameters(parameters)
        panels = convergence._panels(values)
        rules = convergence.rules(_panels=panels)
        moments = _check_support(rules, convergence, values)
        chosen = recipe
        if recipe == "auto":
            scope = None if recipe_registry is None else self.continuous_scope(
                "O1", convergence, parameters, density, rule=rules[0][1],
            )
            chosen = read_workflow_recipe(recipe_registry, scope, allowed={"oop_blocked"}, default="oop_nested",
                                          medium=self.backend, tuning={}, cuda_family="O1")

        def evaluate(route):
            return [(label, self.run(rule, _density_rows(rule, values), fields=fields, coherency=coherency,
                                     recipe=route)) for label, rule in rules]

        try:
            observations = evaluate(chosen)
        except Exception as error:
            if recipe != "auto" or chosen != "oop_blocked" or not cuda_allocation_failure(self.backend, error):
                raise
            observations = None
        if observations is None:
            observations = evaluate("oop_nested")
        return _continuous_result(observations, convergence.relative_tolerance, panels, moments)

    def prepare(self, rule, *, fields=None, coherency=None):
        """Retain the full pole basis for linear edits, optionally at fixed polarization."""
        density = self._incident(fields, coherency) if fields is not None or coherency is not None else None
        started = perf_counter()
        with self.backend.context():
            forms, method, pairs, widths = self._forms(rule, "oop_blocked")
            xp = self.backend.xp
            hermitian = abs(forms-forms.swapaxes(-1, -2).conj())
            scale = float(xp.max(abs(forms))) if forms.size else 0.
            error = float(xp.max(hermitian))/(scale or 1.) if forms.size else 0.
            if error > 1e-11:
                raise ArithmeticError("per-pole polarization response is not Hermitian")
            components = _pack_form(xp, forms)
            if density is not None:
                components = components @ xp.asarray(_project_density(density)).T
            self.backend.synchronize()
        return PreparedOOPSweep(self, rule, density, components,
                                dict(preparation_seconds=perf_counter()-started, executed=method,
                                     ray_pose_evaluations=pairs, effective_pole_blocks=widths, imaginary_peak=error))

    def prepare_continuous(self, convergence, *, fields=None, coherency=None, parameters=None):
        """Prepare angular grids, optionally for known continuous density widths.

        A later width that needs different support rebuilds the pole basis in
        that call. Supply density rows here to include the suitable support
        in preparation when the widths are already available.
        """
        return PreparedContinuousOOP(self, convergence, fields, coherency, parameters)


class PreparedOOPSweep:
    """A resident complete pole basis for fixed or editable laboratory polarization."""

    def __init__(self, request, rule, density, data, diagnostics):
        self._request, self._rule, self._density, self._data = request, rule, density, data
        self.diagnostics = diagnostics.copy()

    @property
    def resident_bytes(self):
        return 0 if self._data is None else self._data.nbytes

    def release(self):
        """Release native cached data. Rebuild by preparing the same request."""
        self._data = None

    def run(self, weights, *, fields=None, coherency=None, recipe="auto", recipe_registry=None, return_host=True):
        if self._data is None:
            raise ValueError("released powder basis must be rebuilt")
        fixed = self._density is not None
        if fixed and (fields is not None or coherency is not None):
            raise ValueError("changing a fixed field requires a new pole basis")
        request = self._request
        density = self._density if fixed else request._incident(fields, coherency)
        xp = request.backend.xp
        weights = _rows(weights, len(self._rule.poles))
        baseline, candidate = ("oop_fixed_retained", "oop_power") if fixed else ("oop_multi_retained", "oop_gram")
        family = "O2" if fixed else "O3"
        with request.backend.context():
            chosen = recipe
            if recipe == "auto":
                scope = None if recipe_registry is None else request._scope(family, self._rule, weights, density, return_host)
                chosen = read_workflow_recipe(recipe_registry, scope, allowed={candidate}, default=baseline,
                                              medium=request.backend, tuning={}, cuda_family=family)
            if chosen not in (baseline, candidate):
                raise ValueError("recipe does not implement this prepared powder observable")
            native = xp.asarray(weights)
            target = None if fixed else xp.asarray(_project_density(density)).T
            try:
                power = self._contract(native, target, chosen)
            except Exception as error:
                if recipe != "auto" or chosen != candidate or not cuda_allocation_failure(request.backend, error):
                    raise
                chosen = baseline
                power = None
            if power is None:
                power = self._contract(native, target, chosen)
            value = request._output(xp.maximum(power, 0.), return_host)
            return OOPResult(value, dict(executed=chosen, ray_pose_evaluations=0,
                                         imaginary_peak=self.diagnostics["imaginary_peak"],
                                         resident_bytes=self.resident_bytes, orientation_mass=weights.sum(axis=1).tolist()))

    def _contract(self, weights, density, recipe):
        xp = self._request.backend.xp
        data = self._data
        shape = (len(weights), *data.shape[1:-1])
        if recipe == "oop_fixed_retained":
            return (weights @ data.reshape(len(data), -1)).reshape(*shape, data.shape[-1])
        if recipe == "oop_power":
            return xp.einsum("dp,peras->deras", weights, data)
        if recipe == "oop_multi_retained":
            projected = data @ density
            return (weights @ projected.reshape(len(data), -1)).reshape(*shape, density.shape[1])
        form = (weights @ data.reshape(len(data), -1)).reshape(*shape, 4)
        return form @ density


def _parameters(parameters):
    values = np.atleast_2d(real_array(parameters, "continuous density parameters"))
    if values.ndim != 2 or values.shape[1] != 3 or not len(values):
        raise ValueError("density parameters must have columns sigma_deg, cos(2γ), sin(2γ)")
    if np.any(values[:, 0] <= 0) or np.any(np.hypot(*values[:, 1:].T) > 1+8*np.finfo(float).eps):
        raise ValueError("each tilt width must be positive and the conditional density nonnegative")
    return values


def _density_rows(rule, parameters):
    return rule.density_weights(*parameters.T)


def _check_support(rules, convergence, values):
    cap = np.deg2rad(convergence.beta_max_deg)
    bound = min(1e-8, convergence.relative_tolerance/5)
    references = []
    for width in np.deg2rad(values[:, 0]):
        endpoint = min(cap/width, 16.)
        if width == 0. or endpoint <= 0.:
            raise OOPConvergenceError("angular width or cap is outside representable support")
        def density(x):
            return x*np.sinc(width*x/np.pi)*np.exp(-.5*x*x)
        mass = quad(density, 0., endpoint, epsabs=0., epsrel=5e-14)[0]
        second = quad(lambda x: x*x*density(x), 0., endpoint, epsabs=0., epsrel=5e-14)[0]
        references.append((mass, second))
    moments = {}
    for label, rule in rules:
        poles = rule.poles
        tilt = np.arctan2(np.linalg.norm(poles[:, :2], axis=1), poles[:, 2])
        gamma = np.arctan2(poles[:, 1], poles[:, 0])
        cos, sin = np.cos(2*gamma), np.sin(2*gamma)
        observations = []
        for row, ((sigma, c, s), (mass, second)) in enumerate(zip(values, references, strict=True)):
            width = np.deg2rad(sigma)
            x = tilt/width
            weight = ((rule.node_measure/width/width)/(2*np.pi))*np.exp(-.5*x*x)
            weight *= np.maximum(0., 1+c*cos+s*sin)
            total = weight.sum()
            if total <= 0 or not np.isfinite(total):
                raise OOPConvergenceError(f"{label} angular support exhausted for row {row}; no resolved mass")
            residuals = (total/mass-1, (weight @ x**2)/second-1, weight @ cos/total-c/2, weight @ sin/total-s/2)
            if not np.isfinite(residuals).all() or max(map(abs, residuals)) > bound:
                raise OOPConvergenceError(
                    f"{label} angular support exhausted for row {row}, orders {convergence.orders}, "
                    f"{len(rule.poles)} poles, {len(rule.spin_rad)} spins; "
                    f"mass, second tilt and conditional moment residuals {list(map(float, residuals))}"
                )
            observations.append(dict(sigma_deg=float(sigma), mass=float(total), second_tilt=float(weight @ x**2/total),
                                     residuals=list(map(float, residuals))))
        moments[label] = observations
    return moments


def _continuous_result(observations, tolerance, panels, moments):
    diagnostics = observations[0][1].diagnostics.copy()
    diagnostics["angular_measure"] = "continuous_solid_angle"
    diagnostics["angular_residuals"] = _check_angular(observations, tolerance)
    diagnostics["angular_support_deg"] = panels
    diagnostics["angular_moments"] = moments
    if all("effective_pole_blocks" in result.diagnostics for _, result in observations):
        diagnostics["angular_pole_blocks"] = {label: result.diagnostics["effective_pole_blocks"]
                                               for label, result in observations}
    diagnostics["ray_pose_evaluations"] = sum(result.diagnostics["ray_pose_evaluations"]
                                              for _, result in observations)
    diagnostics["imaginary_peak"] = max(result.diagnostics["imaginary_peak"] for _, result in observations)
    routes = sorted({result.diagnostics["executed"] for _, result in observations})
    diagnostics["executed"] = routes[0] if len(routes) == 1 else routes
    return OOPResult(observations[0][1].power, diagnostics)


class PreparedContinuousOOP:
    """Linear polarimetric edit basis with physical angular challenges at replay."""

    def __init__(self, request, convergence, fields, coherency, parameters):
        self._request, self._convergence = request, convergence
        self._fields = None if fields is None else frozen(np.asarray(fields))
        self._coherency = None if coherency is None else frozen(np.asarray(coherency))
        values = None if parameters is None else _parameters(parameters)
        self._panels = convergence._panels(values)
        self._rules = convergence.rules(_panels=self._panels)
        if values is not None:
            _check_support(self._rules, convergence, values)
        self._sweeps = self._prepare(self._rules)
        self._released = False

    def _prepare(self, rules):
        return tuple((label, self._request.prepare(rule, fields=self._fields, coherency=self._coherency))
                     for label, rule in rules)

    @property
    def resident_bytes(self):
        return sum(sweep.resident_bytes for _, sweep in self._sweeps)

    def release(self):
        for _, sweep in self._sweeps:
            sweep.release()
        self._released = True

    def run(self, parameters, *, fields=None, coherency=None, recipe="auto", recipe_registry=None):
        if self._released:
            raise ValueError("released powder basis must be rebuilt")
        values = _parameters(parameters)
        panels = self._convergence._panels(values)
        rebuild = panels != self._panels
        rules = self._convergence.rules(_panels=panels) if rebuild else self._rules
        moments = _check_support(rules, self._convergence, values)
        if rebuild:
            for _, sweep in self._sweeps:
                sweep.release()
            self._sweeps = ()
            try:
                self._sweeps = self._prepare(rules)
            except Exception:
                self._released = True
                raise
            self._panels, self._rules = panels, rules
        reference = self._sweeps[0][1]
        request = self._request
        fixed = reference._density is not None
        density = reference._density if fixed else request._incident(fields, coherency)
        family = "O2" if fixed else "O3"
        baseline, candidate = ("oop_fixed_retained", "oop_power") if fixed else ("oop_multi_retained", "oop_gram")
        chosen = recipe
        if recipe == "auto":
            scope = None if recipe_registry is None else request.continuous_scope(
                family, self._convergence, parameters, density, rule=reference._rule,
            )
            chosen = read_workflow_recipe(recipe_registry, scope, allowed={candidate}, default=baseline,
                                          medium=request.backend, tuning={}, cuda_family=family)

        def evaluate(route):
            return [(label, sweep.run(_density_rows(sweep._rule, values), fields=fields, coherency=coherency,
                                      recipe=route)) for label, sweep in self._sweeps]

        try:
            observations = evaluate(chosen)
        except Exception as error:
            if recipe != "auto" or chosen != candidate or not cuda_allocation_failure(request.backend, error):
                raise
            observations = None
        if observations is None:
            observations = evaluate(baseline)
        result = _continuous_result(observations, self._convergence.relative_tolerance, panels, moments)
        result.diagnostics["angular_support_rebuilt"] = rebuild
        result.diagnostics["resident_bytes"] = self.resident_bytes
        return result
