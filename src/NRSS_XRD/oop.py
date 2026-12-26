"""Layered scattering from signed inverse poles and independent specimen spins."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .azimuth import _rotations
from .backends import resolve_backend
from .conventions import frozen, real_array
from .cuda_memory import cuda_allocation_failure
from .layered_scattering import LayeredScattering, ScatteringRegion, _array_identity, _attenuated_repeat, _surface_basis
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
                    crystal_datum=(1., 0., 0.), gamma_shift=0., spin_shift=0.):
        """Generate a Gauss rule in cos(beta) and periodic rules in gamma and spin."""
        if not 0 < beta_max_deg <= 180 or any(type(n) is not int or n < 1 for n in
                                              (beta_nodes, gamma_nodes, spin_nodes)):
            raise ValueError("give a nonempty spherical cap and positive angular orders")
        x, measure = np.polynomial.legendre.leggauss(beta_nodes)
        span = (1-np.cos(np.deg2rad(beta_max_deg)))/2
        cos_beta = np.repeat(1 + (x-1)*span, gamma_nodes)
        gamma = np.tile(2*np.pi*(np.arange(gamma_nodes)+gamma_shift)/gamma_nodes, beta_nodes)
        sin_beta = np.sqrt((1-cos_beta)*(1+cos_beta))
        poles = np.stack([sin_beta*np.cos(gamma), sin_beta*np.sin(gamma), cos_beta], axis=-1)
        spin = 2*np.pi*(np.arange(spin_nodes)+spin_shift)/spin_nodes
        return cls.finite(poles, spin, crystal_datum=crystal_datum,
                          node_measure=np.repeat(measure*2*np.pi*span/gamma_nodes, gamma_nodes))

    def density_weights(self, sigma_deg, cos_2gamma=0., sin_2gamma=0.):
        """Normalized row masses for Gaussian tilt and conditional second harmonics."""
        sigma, c, s = np.broadcast_arrays(*(real_array(x, name) for x, name in (
            (sigma_deg, "sigma_deg"), (cos_2gamma, "cos_2gamma"), (sin_2gamma, "sin_2gamma"),
        )))
        if sigma.ndim > 1 or np.any(sigma <= 0) or np.any(np.hypot(c, s) > 1+8*np.finfo(float).eps):
            raise ValueError("each tilt width must be positive and the conditional density nonnegative")
        beta = np.rad2deg(np.arccos(np.clip(self.poles[:, 2], -1., 1.)))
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

    def rules(self):
        b, g, s = self.orders
        caps = (("beta", (b+4, g, s), 0., 0.), ("gamma", (b, g+5, s), .37, 0.),
                ("spin", (b, g, s+8), 0., .61), ("all", (b+4, g+5, s+8), .37, .61))
        rows = (("reference", self.orders, 0., 0.), *caps)
        return tuple((label, OOPRule.solid_angle(self.beta_max_deg, *orders, crystal_datum=self.crystal_datum,
                                                gamma_shift=self.gamma_shift+gs, spin_shift=self.spin_shift+ss))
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
        residual = np.where(active, abs(result.power-reference), 0.)
        maximum = float(np.max(residual/peaked))
        weak = active & (abs(reference) < 1e-7*peak)
        relative = np.divide(residual, abs(reference), out=np.zeros_like(reference),
                             where=active & ~weak & (reference != 0.))
        if (maximum > tolerance or np.any(relative > 1e-7) or np.any((peak == 0.) & (residual > 0.))
                or np.any(weak & ((residual > 1e-8) | (residual > 1e-11*peak)))):
            raise OOPConvergenceError(f"{label} angular cap unresolved, scaled residual {maximum:.8g}")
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
        elastic_reference_Ainv=region._elastic_reference,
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
    for region in regions:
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
            return None
        if harmonic:
            coefficients = xp.einsum("tm,pstij->psmij", analysis, rotated)
            site = xp.einsum("psrbuq,psnqi,psavi->psnrbauv", reverse, coefficients, incident, optimize=True)
            current = xp.einsum("mn,pmsr,psnrbauv->pmrbauv", synthesis, phase, site, optimize=True)
        else:
            current = xp.einsum("psrbuq,psmqi,psavi,pmsr->pmrbauv", reverse, rotated, incident,
                                phase, optimize=True)
        if region._elastic_terms:
            q = np.linalg.norm(plan.q_lab_Ainv, axis=1)
            isotropic = sum(weight[:, None]*(atomic_f0(element, q)-atomic_f0(element, region._elastic_reference))
                            for element, weight in region._elastic_terms)
            current += xp.einsum("psrbuq,psavq,sr,pmsr->pmrbauv", reverse, incident,
                                 xp.asarray(isotropic*region._occupancy[:, None]), phase, optimize=True)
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

    def __init__(self, stack, energies_eV, beam, rays, regions, *, analyzer_basis=None, backend="numpy",
                 device=None, workspace_bytes=256*2**20, pole_block=8):
        from .polarization import analyzer_reference

        energies = frozen(real_array(energies_eV, "energies_eV"))
        directions = frozen(real_array(rays, "rays"))
        if energies.ndim != 1 or not len(energies) or np.any(energies <= 0):
            raise ValueError("energies_eV must contain ordered positive photon energies")
        if (directions.ndim != 2 or directions.shape[1] != 3 or not len(directions)
                or not np.allclose(np.linalg.norm(directions, axis=-1), 1., atol=1e-12, rtol=0.)):
            raise ValueError("rays must contain outgoing unit vectors")
        if any(type(n) is not int or n <= 0 for n in (workspace_bytes, pole_block)):
            raise ValueError("pole_block and workspace_bytes must be positive integers")
        population = []
        for energy in energies:
            groups = regions(float(energy)) if callable(regions) else regions
            members = (groups,) if isinstance(groups, ScatteringRegion) else tuple(groups)
            if not members or not all(isinstance(r, ScatteringRegion) for r in members):
                raise ValueError("provide a nonempty coherent ScatteringRegion group at each energy")
            population.append(members)
        attributes = dict(stack=stack, beam=beam, energies=energies, rays=directions,
                          workspace_bytes=workspace_bytes, pole_block=pole_block,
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
                        pole_block=self.pole_block, host=return_host, mode=mode)
        analyzer = self.analyzer if isinstance(self.analyzer, str) or self.analyzer is None else _array_identity(self.analyzer)
        response = []
        for energy, regions in zip(self.energies, self.regions, strict=True):
            response.append(dict(
                layers=[(layer.name, layer.thickness_nm, _array_identity(layer.permittivity(energy)))
                        for layer in self.stack.layers],
                regions=[(r.layer, _array_identity(r._positions), _array_identity(r._contrast),
                          _array_identity(r.origin_A), _array_identity(r._occupancy), r._domain_identity(),
                          r._elastic_reference, [(k, _array_identity(w)) for k, w in r._elastic_terms]) for r in regions],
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
        if not n:
            return forms, "no outgoing support", 0
        for e, (energy, regions) in enumerate(zip(self.energies, self.regions, strict=True)):
            plan = LayeredScattering(self.stack, energy, self.beam.k_in, self.rays[self.live], backend=backend.name,
                                     device=backend.device, trial_workspace_bytes=self.workspace_bytes)
            sites = max(r.motif_size for r in regions)
            per_pole = 16*n*(128*sites + (24+sites)*len(rule.spin_rad))
            if recipe == "oop_nested":
                per_pole += 16*sites*len(rule.spin_rad)*16
            block = min(self.pole_block, self.workspace_bytes//per_pole)
            if block < 1:
                actual, block = "oop_nested", 1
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
        return forms, actual, evaluations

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
                forms, route, evaluated = self._forms(rule, chosen)
            except Exception as error:
                if recipe != "auto" or chosen != "oop_blocked" or not cuda_allocation_failure(backend, error):
                    raise
                route = None
            if route is None:
                forms, route, evaluated = self._forms(rule, "oop_nested")
            raw = xp.einsum("dp,peraji,sij->deras", xp.asarray(w), forms, xp.asarray(density), optimize=True)
            peak = float(xp.max(abs(raw.real))) if raw.size else 0.
            imag = float(xp.max(abs(raw.imag)))/(peak or 1.) if raw.size else 0.
            value = self._output(xp.maximum(raw.real, 0.), return_host)
            return OOPResult(value, dict(executed=route, ray_pose_evaluations=evaluated, imaginary_peak=imag,
                                         angular_measure="finite", orientation_mass=w.sum(axis=1).tolist()))

    def continuous_scope(self, family, convergence, parameters, density, *, return_host=True, rule=None):
        if rule is None:
            rule = convergence.rules()[0][1]
        return self._scope(family, rule, _density_rows(rule, parameters), density, return_host,
                           mode=("continuous", convergence.relative_tolerance, convergence.orders,
                                 convergence.beta_max_deg, convergence.crystal_datum,
                                 convergence.gamma_shift, convergence.spin_shift))

    def run_continuous(self, convergence, parameters, *, fields=None, coherency=None, recipe="auto",
                       recipe_registry=None):
        """Resolve continuous shaped powder. Parameters have columns sigma_deg, cos(2γ), sin(2γ)."""
        density = self._incident(fields, coherency)
        rules = convergence.rules()
        chosen = recipe
        if recipe == "auto":
            scope = None if recipe_registry is None else self.continuous_scope(
                "O1", convergence, parameters, density, rule=rules[0][1],
            )
            chosen = read_workflow_recipe(recipe_registry, scope, allowed={"oop_blocked"}, default="oop_nested",
                                          medium=self.backend, tuning={}, cuda_family="O1")

        def evaluate(route):
            return [(label, self.run(rule, _density_rows(rule, parameters), fields=fields, coherency=coherency,
                                     recipe=route)) for label, rule in rules]

        try:
            observations = evaluate(chosen)
        except Exception as error:
            if recipe != "auto" or chosen != "oop_blocked" or not cuda_allocation_failure(self.backend, error):
                raise
            observations = None
        if observations is None:
            observations = evaluate("oop_nested")
        return _continuous_result(observations, convergence.relative_tolerance)

    def prepare(self, rule, *, fields=None, coherency=None):
        """Retain the full pole basis for linear edits, optionally at fixed polarization."""
        density = self._incident(fields, coherency) if fields is not None or coherency is not None else None
        started = perf_counter()
        with self.backend.context():
            forms, method, pairs = self._forms(rule, "oop_blocked")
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
                                     ray_pose_evaluations=pairs, imaginary_peak=error))

    def prepare_continuous(self, convergence, *, fields=None, coherency=None):
        """Prepare the complete pole support for the selected and shifted angular rules."""
        rules = convergence.rules()
        return PreparedContinuousOOP(self, convergence, [
            (label, self.prepare(rule, fields=fields, coherency=coherency)) for label, rule in rules
        ])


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


def _density_rows(rule, parameters):
    values = np.atleast_2d(real_array(parameters, "continuous density parameters"))
    if values.ndim != 2 or values.shape[1] != 3 or not len(values):
        raise ValueError("density parameters must have columns sigma_deg, cos(2γ), sin(2γ)")
    return rule.density_weights(*values.T)


def _continuous_result(observations, tolerance):
    diagnostics = observations[0][1].diagnostics.copy()
    diagnostics["angular_measure"] = "continuous_solid_angle"
    diagnostics["angular_residuals"] = _check_angular(observations, tolerance)
    diagnostics["ray_pose_evaluations"] = sum(result.diagnostics["ray_pose_evaluations"]
                                              for _, result in observations)
    diagnostics["imaginary_peak"] = max(result.diagnostics["imaginary_peak"] for _, result in observations)
    routes = sorted({result.diagnostics["executed"] for _, result in observations})
    diagnostics["executed"] = routes[0] if len(routes) == 1 else routes
    return OOPResult(observations[0][1].power, diagnostics)


class PreparedContinuousOOP:
    """Linear polarimetric edit basis with physical angular challenges at replay."""

    def __init__(self, request, convergence, sweeps):
        self._request, self._convergence, self._sweeps = request, convergence, tuple(sweeps)

    @property
    def resident_bytes(self):
        return sum(sweep.resident_bytes for _, sweep in self._sweeps)

    def release(self):
        for _, sweep in self._sweeps:
            sweep.release()

    def run(self, parameters, *, fields=None, coherency=None, recipe="auto", recipe_registry=None):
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
            return [(label, sweep.run(_density_rows(sweep._rule, parameters), fields=fields, coherency=coherency,
                                      recipe=route)) for label, sweep in self._sweeps]

        try:
            observations = evaluate(chosen)
        except Exception as error:
            if recipe != "auto" or chosen != candidate or not cuda_allocation_failure(request.backend, error):
                raise
            observations = None
        if observations is None:
            observations = evaluate(baseline)
        result = _continuous_result(observations, self._convergence.relative_tolerance)
        result.diagnostics["resident_bytes"] = self.resident_bytes
        return result
