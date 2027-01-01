"""Layered scattering from signed inverse poles and independent specimen spins."""

from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import numpy as np
from scipy.integrate import quad

from .azimuth import _rotations
from .backends import resolve_backend
from .coherence_window import CoherenceDomain
from .conventions import frozen, real_array, wavelength_A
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
        """Construct ordered inverse-pole and spin nodes for a finite population.

        Poles are crystal-Cartesian vectors of shape (pole, 3). Rotations send
        each pole to specimen +z, with ``crystal_datum`` providing zero spin.
        Supply ordered spin angles in radians and an optional measure per pole.
        The measure carries nonnegative mass with a positive sum.
        """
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
    spin_challenge_max_order: int | None = None

    def __post_init__(self):
        if (not 0 < self.beta_max_deg <= 180 or len(self.orders) != 3
                or any(type(n) is not int or n < 1 for n in self.orders)
                or not np.isfinite(self.relative_tolerance) or self.relative_tolerance <= 0
                or not np.isfinite([self.gamma_shift, self.spin_shift]).all()):
            raise ValueError("give finite angular bounds, shifts, orders and tolerance")
        if self.spin_challenge_max_order is not None and (
                type(self.spin_challenge_max_order) is not int or self.spin_challenge_max_order < self.orders[2]+8):
            raise ValueError("spin_challenge_max_order must accommodate the two basic shifted challenges")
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
        """Return the reference quadrature and independent beta, gamma, spin and joint refinements."""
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
    object.__setattr__(placed, "crystal", region.crystal)
    object.__setattr__(placed, "window_reference", region.window_reference)
    return placed


def _rotating_spread(regions, poles):
    """Enclose every rotating site, repeat origin and volume corner."""
    projected = poles[:, :2]
    lows, highs = [], []
    for region in regions:
        sites = region._offsets
        domain = region.domain
        if isinstance(domain, CoherenceDomain):
            sites = region._resolved_window().vertices_A-region.origin_A
            domain = None
        offset = np.zeros(3) if domain is None else region.rotation @ domain.origin_A
        xy = (sites+offset) @ projected.swapaxes(-1, -2)
        low, high = xy.min(axis=1), xy.max(axis=1)
        cell = region.uniform_cell
        if cell is not None:
            placement = projected @ region.rotation
            center = placement @ cell.center_A + projected @ offset
            half = .5*abs(placement @ cell.edges_A).sum(axis=-1)
            low = np.minimum(low, center-half)
            high = np.maximum(high, center+half)
        if domain is not None:
            ends = ((projected @ region.rotation) @ domain.repeat_vectors_A)*(domain.repeats-1)
            low += np.minimum(ends, 0.).sum(axis=-1)
            high += np.maximum(ends, 0.).sum(axis=-1)
        lows.append(low)
        highs.append(high)
    return np.linalg.norm(np.max(highs, axis=0)-np.min(lows, axis=0), axis=-1)


def _field_envelope(stack, energy, elevation):
    upper = []
    for polar in "sp":
        mode = stack.solve(energy, elevation, polar)
        envelope = abs(mode.down)+abs(mode.up)
        if polar == "p":
            envelope *= np.hypot(abs(mode.tangential), abs(mode.normal))
        upper.append(envelope)
    # Each field starts from its passive anchor. Modulus cannot grow as the
    # wave travels from that anchor to a supported site or volume element.
    return np.hypot(*upper)


def _spin_coefficient_envelope(stack, energy, beam, rays, regions, transfer):
    incoming = _field_envelope(stack, energy, np.rad2deg(np.arcsin(-beam[2])))
    outgoing = _field_envelope(stack, energy, np.rad2deg(np.arcsin(rays[:, 2])))
    names = tuple(layer.name for layer in stack.layers)
    amplitude = np.zeros(len(rays))
    for region in regions:
        layer = names.index(region.layer)
        contrast = np.linalg.norm(region._contrast, axis=(-2, -1)) @ region._occupancy
        elastic = sum((abs(weights) @ region._occupancy) *
                      abs(atomic_f0(element, transfer)-atomic_f0(element, region._elastic_reference))
                      for element, weights in region._elastic_terms)
        total = contrast + np.sqrt(3)*elastic
        if region.uniform_cell is not None:
            total *= 2.
        if isinstance(region.domain, CoherenceDomain):
            box = region._resolved_window()
            repeats = np.ceil(box.widths).prod()/np.sqrt(box.expected_cells)
            if region.window_reference == "uniform":
                total *= 2
        else:
            repeats = 1 if region.domain is None else region.domain.copies
        amplitude += float(repeats)*total*incoming[layer]*outgoing[:, layer]
    # Parseval and Cauchy-Schwarz bound the sum of five absolute tensor
    # amplitude coefficients by sqrt(5) times the uniform amplitude bound.
    return 5*amplitude**2


def _spin_alias_tail(bandwidth, order):
    tail = np.full_like(bandwidth, np.inf)
    tail[(bandwidth == 0.) & (order > 4)] = 0.
    mask = (bandwidth > 0.) & (bandwidth < order-4)
    width = bandwidth[mask]
    shift = np.arccosh((order-4)/width)
    with np.errstate(under="ignore", over="ignore"):
        exponent = np.sqrt((order-4-width)*(order-4+width))-(order-4)*shift
        tail[mask] = 2*np.exp(exponent)/(-np.expm1(-order*shift))
    return tail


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


def _normal_slopes(plan, index, *, compact):
    xp = plan.backend.xp
    cache = getattr(plan, "_oop_slopes", None)
    if cache is None:
        plan._oop_slopes = cache = {}
    stream = xp.cuda.get_current_stream().ptr if plan.backend.name == "cupy" else None
    key = index, compact, stream
    if key not in cache:
        hi = xp.stack([mode.depth_wave_number_Ainv[..., index] for mode in plan._modes_in])
        ho = xp.stack([mode.depth_wave_number_Ainv[:, index] for mode in plan._modes_rev], axis=1)
        limit = float(abs(hi.imag).max())+float(abs(ho.imag).max())
        if compact and xp.array_equal(hi[0], hi[1]):
            hi = hi[:1]
        if compact and xp.array_equal(ho[:, 0], ho[:, 1]):
            ho = ho[:, :1]
        sign = xp.asarray([1., -1.])
        slope = (ho[:, :, None, None, None]*sign[None, None, None, :, None]
                 + hi[None, None, :, None, None]*sign[None, None, None, None, :])
        cache[key] = slope, limit
    return cache[key]


def _repeat_shapes(plan, region, poses, spins, lateral, *, compact=False):
    xp = plan.backend.xp
    domain = region.domain
    if domain is None or domain.copies == 1:
        return 1.
    steps = poses @ region.rotation @ domain.repeat_vectors_A
    order = tuple(layer.name for layer in plan.stack.layers).index(region.layer)
    slope, limit = _normal_slopes(plan, order, compact=compact)
    ends = -steps[:, 2, :]*(domain.repeats-1)
    if np.max(abs(ends).sum(axis=-1))*limit > 32:
        return None
    shape = 1.
    for i, count in enumerate(domain.repeats):
        if count == 1:
            continue
        z = xp.asarray(steps[:, 2, i])[:, None, None, None, None, None, None]*slope
        xy = xp.asarray(np.einsum("mij,pj->pmi", spins[:, :2], steps[:, :, i]))
        phase = (xy @ lateral.T)[..., None, None, None, None]
        exponent = -1j*(phase+z)
        if compact and count <= 8:
            step = xp.exp(exponent)
            series = 1+step
            for _ in range(2, count):
                series = 1+step*series
            shape = shape*series
            continue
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


def _uniform_bounds(stack, region, poses, *, depth_shift=0.):
    """Validate all site, repeat and uniform-reference depth extrema per pole."""
    layers = tuple(layer.name for layer in stack.layers)
    index = layers.index(region.layer)
    z = poses[:, 2]
    local_z = z @ region.rotation
    cell = region.uniform_cell
    base = -region.origin_A[2]+depth_shift
    domain = region.domain
    if domain is not None:
        base = base - local_z @ domain.origin_A
    sites = base + ((-z @ region._offsets.T).T)
    depth = base - local_z @ cell.center_A
    extent = abs(local_z @ cell.edges_A).sum(axis=1)/2
    near = np.minimum(sites.min(axis=0), depth-extent)
    far = np.maximum(sites.max(axis=0), depth+extent)
    if domain is not None:
        ends = -(local_z @ domain.repeat_vectors_A)*(domain.repeats-1)
        near += np.minimum(ends, 0.).sum(axis=-1)
        far += np.maximum(ends, 0.).sum(axis=-1)
    invalid = ~(np.isfinite(near) & np.isfinite(far))
    if index > 0:
        invalid |= near < stack.interface_depth_A[index-1]
    if index < len(layers)-1:
        invalid |= far > stack.interface_depth_A[index]
    if invalid.any():
        pole = np.flatnonzero(invalid)[0]
        raise ValueError(f"uniform cell or sites extend outside optical layer {region.layer!r} at pole {pole}")


def _uniform_pole_paths(plan, region, poses, rotations, lateral, *, prevalidated=False, compact=False):
    """Use fixed-pole field samples and a spin-dependent uniform-cell factor."""
    xp = plan.backend.xp
    cell = region.uniform_cell
    name = region.layer
    index = tuple(layer.name for layer in plan.stack.layers).index(name)
    if not prevalidated:
        _uniform_bounds(plan.stack, region, poses)
    slope, _ = _normal_slopes(plan, index, compact=compact)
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


def _angular_data(plan, spin, harmonic):
    xp = plan.backend.xp
    rotations = _rotations(spin)
    if not harmonic:
        return rotations, xp.asarray(rotations), None, None
    grid = 2*np.pi*np.arange(5)/5
    modes = np.arange(-2, 3)
    return (rotations, xp.asarray(_rotations(grid)), xp.asarray(np.exp(-1j*np.outer(grid, modes))/5),
            xp.asarray(np.exp(1j*np.outer(spin, modes))))


@lru_cache(maxsize=1)
def _cuda_spin_phase_kernel():
    from cupy import ElementwiseKernel

    return ElementwiseKernel(
        "raw float64 sites, raw float64 angles, raw float64 rays, int32 nray, int32 nspin, int32 nsite, "
        "float64 ox, float64 oy", "complex128 phase",
        """
        long long group = i / nsite;
        long long sp = group % nspin;
        long long ray = (group / nspin) % nray;
        long long site = (group / ((long long)nspin*nray))*nsite + i % nsite;
        double x = sites[2*site], y = sites[2*site+1];
        double c = angles[2*sp], s = angles[2*sp+1];
        double argument = -((c*x - s*y + ox)*rays[2*ray] + (s*x + c*y + oy)*rays[2*ray+1]);
        double si, co;
        sincos(argument, &si, &co);
        phase = complex<double>(co, si);
        """,
        "nrss_xrd_spin_position_phase_f64",
    )


def _blocked_paths(plan, regions, poses, spin, *, harmonic=True, sparse=False, angular=None, prevalidated=False):
    # At fixed outer pole the depths are constant under the inner +Z spin.
    # Five modes describe each rotated site tensor. Its phase is evaluated at
    # every supplied spin, before summing sites and coherent propagation paths.
    xp = plan.backend.xp
    lateral = xp.asarray(plan.q_lab_Ainv[:, :2])
    rotations, rotation, analysis, synthesis = _angular_data(plan, spin, harmonic) if angular is None else angular
    paths = None
    cells = any(region.uniform_cell is not None for region in regions)
    for region in regions:
        background = None
        if region.uniform_cell is not None:
            background = _uniform_pole_paths(plan, region, poses, rotations, lateral,
                                             prevalidated=prevalidated, compact=sparse)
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
        native_phase = harmonic and sparse and plan.backend.name == "cupy"
        if native_phase:
            dims = len(poses), len(lateral), len(spin), region.motif_size
            phase_by_ray = _cuda_spin_phase_kernel()(xp.ascontiguousarray(xp.asarray(xyz[..., :2])),
                xp.ascontiguousarray(xp.asarray(rotations[:, :2, 0])), xp.ascontiguousarray(lateral),
                *map(np.int32, dims[1:]), *map(float, region.origin_A[:2]), size=int(np.prod(dims))).reshape(dims)
        else:
            xy = xp.asarray(np.einsum("mij,psj->pmsi", rotations[:, :2], xyz)+region.origin_A[:2])
            phase = xp.exp(-1j*(xy @ lateral.T))
        shape = _repeat_shapes(plan, region, poses, rotations, lateral, compact=sparse)
        if shape is None:
            return _blocked_cell_paths(plan, regions, poses, spin, blocked=harmonic) if cells else None
        anisotropic = np.flatnonzero(~region._isotropic) if sparse and harmonic else None
        if anisotropic is not None and len(anisotropic) == region.motif_size:
            anisotropic = None
        active = factors if anisotropic is None else factors[:, anisotropic]
        rotated = rotation[None, None] @ active[:, :, None] @ rotation.swapaxes(-1, -2)[None, None]
        if harmonic:
            coefficients = None if active.shape[1] == 0 else xp.einsum("tm,pstij->psmij", analysis, rotated)
            if anisotropic is None:
                site = xp.einsum("psrbuq,psnqi,psavi->psnrbauv", reverse, coefficients, incident, optimize=True)
                central = site[:, :, 2]
            else:
                tensor = factors.copy()
                scalar = xp.asarray(region._contrast[:, 0, 0]*region._occupancy)
                tensor[:, region._isotropic] = scalar[None, region._isotropic, None, None]*xp.eye(3)
                if len(anisotropic):
                    tensor[:, anisotropic] = coefficients[:, :, 2]
                central = xp.einsum("psrbuq,psqi,psavi->psrbauv", reverse, tensor, incident, optimize=True)
            if region._elastic_terms:
                q = np.linalg.norm(plan.q_lab_Ainv, axis=1)
                isotropic = sum(weight[:, None]*(atomic_f0(element, q)-atomic_f0(element, region._elastic_reference))
                                for element, weight in region._elastic_terms)
                overlap = xp.einsum("psrbuq,psavq->psrbauv", reverse, incident, optimize=True)
                central += overlap*xp.asarray(isotropic*region._occupancy[:, None])[None, ..., None, None, None, None]
            if not native_phase:
                phase_by_ray = xp.ascontiguousarray(phase.transpose(0, 3, 1, 2))
            current = xp.zeros((len(poses), len(lateral), len(spin), 16), dtype=xp.complex128)
            for m in range(5):
                phases, source = phase_by_ray, central
                if m != 2:
                    if anisotropic is None:
                        source = site[:, :, m]
                    elif len(anisotropic):
                        phases = phase_by_ray[..., anisotropic]
                        source = xp.einsum("psrbuq,psqi,psavi->psrbauv", reverse[:, anisotropic],
                                           coefficients[:, :, m], incident[:, anisotropic], optimize=True)
                    else:
                        continue
                ordered = xp.ascontiguousarray(source.transpose(0, 2, 1, 3, 4, 5, 6))
                current += (phases @ ordered.reshape(len(poses), len(lateral), source.shape[1], 16)
                            )*synthesis[:, m, None]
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


def _jones(plan, paths, analyzer):
    xp = plan.backend.xp
    jones = paths.sum(axis=(-1, -2))
    if analyzer is not None and not (isinstance(analyzer, str) and analyzer == "surface"):
        projection, _ = outgoing_analyzers(plan.k_in, plan.k_out, analyzer, default="surface")
        rev = xp.asarray(projection @ plan.outgoing_basis.swapaxes(-1, -2))
        jones = xp.einsum("rab,pmrbi->pmrai", rev, jones)
    return jones


def _form(plan, paths, analyzer):
    xp = plan.backend.xp
    jones = _jones(plan, paths, analyzer)
    return xp.einsum("pmrai,pmraj->praij", jones.conj(), jones)/paths.shape[1]


def _jones_factor(xp, jones):
    """Compress the spin dimension before forming any squared response."""
    first, second = jones[..., 0], jones[..., 1]
    r00 = xp.linalg.norm(first, axis=1)
    unit = first / xp.where(r00 == 0, 1., r00)[:, None]
    r01 = (unit.conj()*second).sum(axis=1)
    residual = second - unit*r01[:, None]
    # Reorthogonalize once so subtraction of the first direction preserves
    # the residual vector even when the original columns almost coincide.
    correction = (unit.conj()*residual).sum(axis=1)
    r01 += correction
    r11 = xp.linalg.norm(residual - unit*correction[:, None], axis=1)
    return xp.stack((r00, r11, r01.real, r01.imag), axis=-1)/np.sqrt(first.shape[1])


def _pack_factor(xp, components):
    r00, r11, real, imag = xp.moveaxis(components, -1, 0)
    return xp.stack((r00**2, r11**2+real**2+imag**2, 2*r00*real, 2*r00*imag), axis=-1)


def _factor_power(xp, components, states):
    r00, r11, real, imag = xp.moveaxis(components, -1, 0)[..., None, None]
    first = r00*states[:, 0, :] + (real+1j*imag)*states[:, 1, :]
    second = r11*states[:, 1, :]
    return (abs(first)**2+abs(second)**2).sum(axis=-1)


def _unstable_power(power, scale):
    # Reserve a tenth of the 1e-7 channel tolerance for errors from the
    # order-epsilon subtraction of the Gram terms.
    return (scale > 0.) & (power <= 1e-6*scale)


def _window_pole_grams(plan, regions, poses, spin, analyzer, *, method):
    """Integrate a Jones second moment at each pose before averaging powers."""
    xp = plan.backend.xp
    output = xp.zeros((len(poses), len(plan.valid), 2, 2, 2), dtype=xp.complex128)
    rotations = _rotations(spin)
    for index, pose in enumerate(poses):
        for turn in rotations:
            placed = tuple(_orient(region, turn @ pose) for region in regions)
            moments = plan.window_statistics(placed, method=method)
            output[index] += plan._analyzed_window_gram(moments, analyzer)/len(spin)
    return output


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

    def _incident_modes(self, fields, density):
        if fields is not None:
            return (polarization_vectors(self.beam.k_in, fields) @ _surface_basis(self.beam.k_in).T)[..., None]
        values, vectors = np.linalg.eigh(density)
        return vectors*np.sqrt(np.maximum(values, 0.))[:, None, :]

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

    def _forms(self, rule, recipe, *, density=None, modes=None):
        backend = self.backend
        xp = backend.xp
        n = int(self.live.sum())
        width = 4 if density is None else len(density)
        forms = xp.empty((len(rule.poles), len(self.energies), n, 2, width), dtype=xp.float64)
        rho, states = (None, None) if density is None else (xp.asarray(density), xp.asarray(modes))
        actual, evaluations = recipe, 0
        widths = []
        slots = {}
        corrections = 0
        imaginary_peak = 0.
        signed_minimum = 0.
        window_methods = {}
        if not n:
            return forms, dict(executed="no outgoing support", ray_pose_evaluations=0, effective_pole_blocks=widths,
                               imaginary_peak=imaginary_peak, signed_power_min_e2=signed_minimum,
                               stable_pole_channels=corrections)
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
            windowed = any(isinstance(region.domain, CoherenceDomain) for region in regions)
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
                if windowed:
                    method = "path_overlap" if recipe == "oop_nested" else "path_fast"
                    gram = _window_pole_grams(plan, regions, poses, rule.spin_rad, self.analyzer, method=method)
                    if density is None:
                        # The statistical pair integral is already a second
                        # moment. Retain its two-state positive factor.
                        a = xp.sqrt(xp.maximum(0., gram[..., 0, 0].real))
                        b = gram[..., 0, 1]/xp.where(a > 0., a, 1.)
                        c = xp.sqrt(xp.maximum(0., gram[..., 1, 1].real-abs(b)**2))
                        forms[piece, e] = xp.stack((a, c, b.real, b.imag), axis=-1)
                    else:
                        raw = xp.einsum("praji,sij->pras", gram, rho, optimize=True)
                        peak = float(xp.max(abs(raw.real)))
                        imaginary_peak = max(imaginary_peak, float(xp.max(abs(raw.imag)))/(peak or 1.))
                        signed_minimum = min(signed_minimum, float(xp.min(raw.real)))
                        forms[piece, e] = raw.real
                    count = len(poses)*len(rule.spin_rad)*n
                    evaluations += count
                    window_methods[method] = window_methods.get(method, 0)+count
                    continue
                paths = (_blocked_paths(plan, regions, poses, rule.spin_rad, harmonic=actual == "oop_blocked")
                         if self.workspace_bytes >= per_pole else None)
                if paths is None:
                    paths = _nested_paths(plan, regions, poses, rule.spin_rad)
                    actual = "oop_nested"
                jones = _jones(plan, paths, self.analyzer)
                if density is None:
                    forms[piece, e] = _jones_factor(xp, jones)
                else:
                    gram = xp.einsum("pmrai,pmraj->praij", jones.conj(), jones)/len(rule.spin_rad)
                    raw = xp.einsum("praji,sij->pras", gram, rho, optimize=True)
                    peak = float(xp.max(abs(raw.real)))
                    imaginary_peak = max(imaginary_peak, float(xp.max(abs(raw.imag)))/(peak or 1.))
                    signed_minimum = min(signed_minimum, float(xp.min(raw.real)))
                    scale = xp.einsum("praji,sij->pras", abs(gram), abs(rho), optimize=True)
                    unstable = _unstable_power(raw.real, scale)
                    count = int(xp.count_nonzero(unstable))
                    if count:
                        projected = xp.einsum("pmrai,sik->pmrask", jones, states, optimize=True)
                        stable = (abs(projected)**2).sum(axis=(1, -1))/len(rule.spin_rad)
                        raw.real[...] = xp.where(unstable, stable, raw.real)
                        corrections += count
                    forms[piece, e] = raw.real
                evaluations += len(poses)*len(rule.spin_rad)*n
        return forms, dict(executed=actual, ray_pose_evaluations=evaluations, effective_pole_blocks=widths,
                           imaginary_peak=imaginary_peak, signed_power_min_e2=signed_minimum,
                           stable_pole_channels=corrections, window_path_methods=window_methods)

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
        modes = self._incident_modes(fields, density)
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
                forms, diagnostics = self._forms(rule, chosen, density=density, modes=modes)
            except Exception as error:
                if recipe != "auto" or chosen != "oop_blocked" or not cuda_allocation_failure(backend, error):
                    raise
                diagnostics = None
            if diagnostics is None:
                forms, diagnostics = self._forms(rule, "oop_nested", density=density, modes=modes)
            raw = xp.einsum("dp,peras->deras", xp.asarray(w), forms)
            value = self._output(xp.maximum(raw, 0.), return_host)
            diagnostics.update(angular_measure="finite", orientation_mass=w.sum(axis=1).tolist())
            return OOPResult(value, diagnostics)

    def continuous_scope(self, family, convergence, parameters, density, *, return_host=True, rule=None):
        """Fingerprint a continuous powder request, including angular support, density and return residency."""
        values = _parameters(parameters)
        panels = convergence._panels(values)
        if rule is None:
            rule = convergence.rules(_panels=panels)[0][1]
        return self._scope(family, rule, _density_rows(rule, values), density, return_host,
                           mode=("continuous", convergence.relative_tolerance, convergence.orders,
                                 convergence.beta_max_deg, convergence.crystal_datum,
                                 convergence.gamma_shift, convergence.spin_shift, panels,
                                 convergence.spin_challenge_max_order, "physical-spin-v2"))

    def _spin_certificate(self, rules, convergence):
        live = self.rays[self.live]
        shape = (len(self.energies), len(live))
        norms = np.linalg.norm(live[:, :2]-self.beam.k_in[:2], axis=-1)
        wave = np.asarray([2*np.pi/wavelength_A(e)*np.sqrt(self.stack.layers[0].permittivity(e)[0].real)
                           for e in self.energies])
        bounds = np.zeros((len(rules), *shape))
        budget = np.zeros_like(bounds)
        if not len(live):
            return bounds, budget
        spans = {}
        for energy, regions in enumerate(self.regions):
            key = tuple(map(id, regions))
            if key not in spans:
                spans[key] = np.asarray([_rotating_spread(regions, rule.rotations).max() for _, rule in rules])
            bounds[:, energy] = spans[key][:, None]*wave[energy]*norms
        for rule_index, (label, rule) in enumerate(rules):
            order = len(rule.spin_rad)
            tail = _spin_alias_tail(bounds[rule_index], order)
            missing = np.argwhere(~np.isfinite(tail))
            if len(missing):
                energy, local = missing[0]
                ray = np.flatnonzero(self.live)[local]
                raise OOPConvergenceError(
                    f"{label} uniform spin support exhausted for row 0 at energy {energy}, ray {ray}; "
                    f"phase bandwidth {bounds[rule_index, energy, local]:.8g}, "
                    f"attempted orders {convergence.orders}, spin order {order}; "
                    "uncertified Fourier tail"
                )
            budget[rule_index] = tail
        for i, (energy, regions) in enumerate(zip(self.energies, self.regions, strict=True)):
            if budget[:, i].any():
                transfer = wave[i]*np.linalg.norm(live-self.beam.k_in, axis=-1)
                coefficients = _spin_coefficient_envelope(
                    self.stack, energy, self.beam.k_in, live, regions, transfer,
                )
                budget[:, i] *= coefficients
        return bounds, budget

    def _check_spin(self, result, certificate, convergence):
        bounds, tails = certificate
        if not self.live.any():
            return []
        power = result.power[:, :, self.live]
        local = power.sum(axis=-2)
        scale = local.max(axis=(0, 2), keepdims=True)
        # Use the polarization-pair power for the spin absolute allowance.
        # Independent cross-channel comparisons still apply to weak powers.
        allowance = np.minimum(1e-8, min(1e-11, convergence.relative_tolerance)*scale)/4
        limits = allowance[0, :, 0].min(axis=-1)
        invalid = (~np.isfinite(tails)) | (tails > limits[None, :, None])
        misses = np.argwhere(invalid)
        if len(misses):
            rule, energy, index = misses[0]
            ray = np.flatnonzero(self.live)[index]
            raise OOPConvergenceError(
                f"uniform spin tail above the absolute budget at challenge {rule}, energy {energy}, ray {ray}; "
                f"phase bandwidth {bounds[rule, energy, index]:.8g}, attempted orders {convergence.orders}, "
                f"absolute residual bound {tails[rule, energy, index]:.8g} e²"
            )
        return [dict(max_phase_bandwidth=float(width.max()), max_absolute_alias_e2=float(tail.max()))
                for width, tail in zip(bounds, tails, strict=True)]

    def _continuous_rules(self, convergence, panels):
        rules = convergence.rules(_panels=panels)
        certificate = self._spin_certificate(rules, convergence)
        width = certificate[0][0].max(initial=0.)
        beta, gamma, spin = convergence.orders
        if width < .62*(spin-4):
            return rules, certificate
        # A nearby periodic grid is not an independent check when many
        # positional harmonics remain near the Nyquist order of the rule.
        order = max(spin+17, (5*spin+3)//4)
        cap = order if convergence.spin_challenge_max_order is None else convergence.spin_challenge_max_order
        if order > cap:
            raise OOPConvergenceError(f"wide spin check needs order {order} above caller cap {cap}; "
                                      f"phase bandwidth {width:.8g}, attempted orders {convergence.orders}")
        wider = OOPRule.solid_angle(convergence.beta_max_deg, beta, gamma, order,
                                    crystal_datum=convergence.crystal_datum,
                                    gamma_shift=convergence.gamma_shift, spin_shift=convergence.spin_shift+.283,
                                    _panels=panels)
        bound, residual = self._spin_certificate((("wide_spin", wider),), convergence)
        return (*rules, ("wide_spin", wider)), (np.concatenate([certificate[0], bound]),
                                                np.concatenate([certificate[1], residual]))

    def run_continuous(self, convergence, parameters, *, fields=None, coherency=None, recipe="auto",
                       recipe_registry=None):
        """Resolve continuous shaped powder. Parameters have columns sigma_deg, cos(2γ), sin(2γ)."""
        density = self._incident(fields, coherency)
        values = _parameters(parameters)
        panels = convergence._panels(values)
        rules, certificate = self._continuous_rules(convergence, panels)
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
        result = _continuous_result(observations, convergence.relative_tolerance, panels, moments)
        result.diagnostics["uniform_spin_certificate"] = self._check_spin(result, certificate, convergence)
        return result

    def prepare(self, rule, *, fields=None, coherency=None):
        """Retain the full pole basis for linear edits, optionally at fixed polarization."""
        density = self._incident(fields, coherency) if fields is not None or coherency is not None else None
        modes = None if density is None else self._incident_modes(fields, density)
        started = perf_counter()
        with self.backend.context():
            components, diagnostics = self._forms(rule, "oop_blocked", density=density, modes=modes)
            self.backend.synchronize()
        diagnostics["preparation_seconds"] = perf_counter()-started
        return PreparedOOPSweep(self, rule, density, components, diagnostics)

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
        """Bytes of retained basis data on the selected backend."""
        return 0 if self._data is None else self._data.nbytes

    def release(self):
        """Release native cached data. Rebuild by preparing the same request."""
        self._data = None

    def run(self, weights, *, fields=None, coherency=None, recipe="auto", recipe_registry=None, return_host=True):
        """Evaluate ordered pole-weight rows against the prepared spin basis.

        Fields may be changed when the basis was prepared for multiple
        incident states. A fixed-field basis retains its original state.
        The answer is analyzer-resolved power on the prepared rays.
        Set ``return_host=False`` to retain native arrays. Rebuild after release.
        """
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
            modes = None if fixed else xp.asarray(request._incident_modes(fields, density))
            try:
                power, corrected, signed = self._contract(native, density, modes, chosen)
            except Exception as error:
                if recipe != "auto" or chosen != candidate or not cuda_allocation_failure(request.backend, error):
                    raise
                chosen = baseline
                power = None
            if power is None:
                power, corrected, signed = self._contract(native, density, modes, chosen)
            value = request._output(xp.maximum(power, 0.), return_host)
            return OOPResult(value, dict(executed=chosen, ray_pose_evaluations=0,
                                         imaginary_peak=self.diagnostics["imaginary_peak"],
                                         signed_power_min_e2=min(signed, self.diagnostics["signed_power_min_e2"]),
                                         stable_output_channels=corrected,
                                         resident_bytes=self.resident_bytes, orientation_mass=weights.sum(axis=1).tolist()))

    def _contract(self, weights, density, modes, recipe):
        xp = self._request.backend.xp
        data = self._data
        shape = (len(weights), *data.shape[1:-1])
        if recipe == "oop_fixed_retained":
            return (weights @ data.reshape(len(data), -1)).reshape(*shape, data.shape[-1]), 0, 0.
        if recipe == "oop_power":
            return xp.einsum("dp,peras->deras", weights, data), 0, 0.
        if recipe == "oop_multi_retained":
            projected = _factor_power(xp, data, modes)
            return (weights @ projected.reshape(len(data), -1)).reshape(*shape, len(density)), 0, 0.
        packed = _pack_factor(xp, data)
        form = (weights @ packed.reshape(len(data), -1)).reshape(*shape, 4)
        target = xp.asarray(_project_density(density)).T
        power = form @ target
        signed = min(0., float(xp.min(power))) if power.size else 0.
        # A bound from the diagonal terms also covers cancellation in the
        # off-diagonal sum over poles, by the Cauchy-Schwarz inequality.
        scale = 2*(form[..., :2] @ target[:2])
        unstable = _unstable_power(power, scale)
        count = int(xp.count_nonzero(unstable))
        if count:
            stable, _, _ = self._contract(weights, density, modes, "oop_multi_retained")
            power = xp.where(unstable, stable, power)
        return power, count, signed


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
    diagnostics["signed_power_min_e2"] = min(result.diagnostics["signed_power_min_e2"] for _, result in observations)
    for name in ("stable_pole_channels", "stable_output_channels"):
        diagnostics[name] = sum(result.diagnostics.get(name, 0) for _, result in observations)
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
        self._rules, self._spin, self._sweeps = None, None, ()
        self._released = False
        try:
            self._rules, self._spin = request._continuous_rules(convergence, self._panels)
        except OOPConvergenceError:
            if values is not None:
                raise
            # The caller has yet to provide a density. Its support can change
            # the physical bound, so defer the certificate to the first replay.
            return
        if values is not None:
            _check_support(self._rules, convergence, values)
        self._sweeps = self._prepare(self._rules)

    def _prepare(self, rules):
        return tuple((label, self._request.prepare(rule, fields=self._fields, coherency=self._coherency))
                     for label, rule in rules)

    @property
    def resident_bytes(self):
        """Bytes of retained basis data on the selected backend."""
        return sum(sweep.resident_bytes for _, sweep in self._sweeps)

    def release(self):
        """Release the retained angular bases and close this prepared sweep."""
        for _, sweep in self._sweeps:
            sweep.release()
        self._released = True

    def run(self, parameters, *, fields=None, coherency=None, recipe="auto", recipe_registry=None):
        """Evaluate density parameter rows with independent angular refinements.

        Rebuild the retained basis when the angular support changes.
        Compare reference and refined rules and raise on unresolved
        quadrature. Results include density moments, power and diagnostics.
        Prepare a new object after release.
        """
        if self._released:
            raise ValueError("released powder basis must be rebuilt")
        values = _parameters(parameters)
        panels = self._convergence._panels(values)
        rebuild = self._rules is None or panels != self._panels
        if rebuild:
            rules, certificate = self._request._continuous_rules(self._convergence, panels)
        else:
            rules, certificate = self._rules, self._spin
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
            self._spin = certificate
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
        result.diagnostics["uniform_spin_certificate"] = request._check_spin(result, self._spin, self._convergence)
        result.diagnostics["angular_support_rebuilt"] = rebuild
        if rebuild:
            result.diagnostics["ray_pose_evaluations"] += sum(
                sweep.diagnostics["ray_pose_evaluations"] for _, sweep in self._sweeps
            )
        result.diagnostics["resident_bytes"] = self.resident_bytes
        return result
