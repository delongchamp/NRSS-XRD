"""Canonical OOP race requests and independent quadrature checks."""

from dataclasses import replace
from hashlib import sha256
import json
from time import perf_counter

import numpy as np
from scipy.special import roots_legendre

from NRSS_XRD import Beam, Layer, LayeredPowder, LayeredScattering, LayerStack, OOPConvergence
from NRSS_XRD import OpticalConstants, ScatteringRegion
from NRSS_XRD.oop import _blocked_paths
from NRSS_XRD.qualification import stable_digest


ORDERS = (16, 32, 49)
O3_EDIT_VARIANTS = {
    "1x8": (1, 8), "4x8": (4, 8), "16x8": (16, 8),
    "32x2": (32, 2), "32x4": (32, 4), "32x32": (32, 32),
}


def _complex(values):
    array = np.asarray(values)
    return array[..., 0]+1j*array[..., 1]


def _basis(beam):
    s = np.array([0., 1., 0.])
    return np.stack([s, np.cross(beam.k_in, s)])


def _rotations(angle):
    c, s = np.cos(angle), np.sin(angle)
    zero, one = np.zeros_like(c), np.ones_like(c)
    return np.stack([c, -s, zero, s, c, zero, zero, zero, one], axis=-1).reshape(-1, 3, 3)


def _explicit_paths(plan, region, parents, angles):
    positions = region._offsets @ parents.swapaxes(-1, -2)
    depths = -positions[..., 2]-region.origin_A[2]
    inc, out = plan._fields(region.layer, depths.ravel(), paths=True)
    inc = inc.reshape(*depths.shape, *inc.shape[1:])
    out = out.reshape(*depths.shape, *out.shape[1:])
    rotations = _rotations(angles)
    full = rotations[None] @ parents[:, None]
    tensors = full[:, :, None] @ region._contrast @ full.swapaxes(-1, -2)[:, :, None]
    tensors *= region._occupancy[None, None, :, None, None]
    lateral = np.einsum("mxy,psy->pmsx", rotations, positions)[..., :2] + region.origin_A[:2]
    phase = np.exp(-1j*(lateral @ plan.q_lab_Ainv[:, :2].T))
    return np.einsum("psrbuq,pmsqi,psavi,pmsr->pmrbauv", out, tensors, inc, phase, optimize=True)


def _independent_rule(settings, density_parameters):
    nx, ny, nm = 26, 51, 103
    x, measure = roots_legendre(nx)
    u = 1+(x-1)*(1-np.cos(np.deg2rad(settings["beta_bounds_deg"][1])))/2
    gamma = 2*np.pi*(np.arange(ny)+.483)/ny
    xx, yy = np.broadcast_arrays(np.sqrt(1-u[:, None]**2)*np.cos(gamma),
                                 np.sqrt(1-u[:, None]**2)*np.sin(gamma))
    direction = np.stack([xx, yy, np.broadcast_to(u[:, None], xx.shape)], axis=-1).reshape(-1, 3)
    datum = np.asarray(settings["crystal_datum"])
    align = datum - (direction @ datum)[:, None]*direction
    align /= np.linalg.norm(align, axis=-1, keepdims=True)
    parents = np.stack([align, np.cross(direction, align), direction], axis=1)
    sigma, c, s = density_parameters.T[:, :, None, None]
    beta = np.rad2deg(np.arccos(u))
    weight = (measure*np.exp(-.5*(beta/sigma[..., 0])**2))[..., None]
    weight = (weight*(1+c*np.cos(2*gamma)+s*np.sin(2*gamma))).reshape(len(sigma), -1)
    weight /= weight.sum(axis=1, keepdims=True)
    return parents, 2*np.pi*(np.arange(nm)+.715)/nm, weight


def _model(settings, row):
    def medium(name, index, thickness=None):
        return Layer(name, OpticalConstants(None, index, scope="bulk", quantity="index_decrement"),
                     thickness_nm=thickness)

    stack = LayerStack(Layer("vacuum"),
                       [medium(settings["host"], np.diag(_complex(settings["film_index_decrement_diag"])),
                               settings["film_nm"])],
                       medium("back", _complex(settings["backing_index_decrement"])))
    energies = np.asarray(row["energies_eV"])
    responses = _complex(row["spectral_tensors"])
    regions = {
        e: ScatteringRegion(settings["host"], settings["positions_A"], f, origin_A=settings["anchor_A"],
                            occupancy=settings["occupancy"]) for e, f in zip(energies, responses, strict=True)
    }
    for e, f in zip(energies, responses, strict=True):
        np.testing.assert_array_equal(regions[e]._contrast, f)
    return stack, energies, regions


def prepare_edits(parameters, canonical_states, variant, guard):
    """Extend the canonical request with explicitly ordered valid laboratory states."""
    if variant not in O3_EDIT_VARIANTS:
        raise ValueError(f"unrecognized prepared O3 variant: {variant}")
    count, fields = (1, 1) if guard == 2 else O3_EDIT_VARIANTS[variant]
    edits = parameters[np.arange(count) % len(parameters)].copy()
    edits[:, 0] += .002 * np.arange(count)
    edits[:, 1] *= 1 - 1e-4 * np.arange(count)
    angles = 2 * np.pi * (np.arange(32) + .317 + .19 * guard) / 32
    polarization = np.column_stack([np.cos(angles), (.7 + .2j) * np.sin(angles)])
    polarization /= np.linalg.norm(polarization, axis=1, keepdims=True)
    states = polarization[..., None] * polarization[:, None, :].conj()
    states[:len(canonical_states)] = canonical_states
    return edits, states[:fields]


def make_comparison(family, backend, hardening, guard, *, pole_widths=None, development=False, variant=None,
                    development_shape=None, spin_order=None):
    from qualification_cases import Comparison

    path = hardening/"plans"/"oop-inputs"/f"{family}.json"
    content = path.read_bytes()
    settings = json.loads(content)
    specs = json.loads((hardening/"plans"/"oop.json").read_bytes())
    spec, = (item for item in specs if item["family"] == family and item["backend"] == backend)
    digest = sha256(content).hexdigest()
    if (digest != spec["physical_inputs_sha256"] or spec["oop"] != settings["contract"]
            or settings["regime"] != family):
        raise ValueError("OOP canonical input bytes or contract changed")
    role = ("primary", "held_out", "sentinel")[guard]
    row = settings["roles"][role]
    stack, energies, regions = _model(settings, row)
    offset = .027 if development else 0.
    if variant is not None and not development:
        offset = (.051, -.062, .039)[guard]
    beam = Beam.grazing(row["incidence_deg"]+offset, "p")
    rays = np.asarray(row["outgoing_xyz"])
    parameters = np.array([[d[k] for k in ("sigma_deg", "cos_2gamma", "sin_2gamma")]
                           for d in row["pole_distributions"]])
    rho_sp = _complex(row["rho_sp"])
    if variant is not None:
        if family != "O3":
            raise ValueError("prepared edit variants require the O3 comparison")
        parameters, rho_sp = prepare_edits(parameters, rho_sp, variant, guard)
    if development_shape is not None:
        if not development or family not in ("O2", "O3"):
            raise ValueError("development edits require a prepared development workload")
        count, fields = development_shape
        parameters = parameters[np.arange(count) % len(parameters)].copy()
        parameters[:, 0] += .002*np.arange(count)
        angle = .317+.173*np.arange(fields)
        state = np.column_stack([np.cos(angle), np.exp(.2j)*np.sin(angle)])
        rho_sp = state[..., None]*state[:, None, :].conj()
    basis = _basis(beam)
    rho_lab = basis.T @ rho_sp @ basis
    orders = ORDERS if spin_order is None else (*ORDERS[:2],spin_order)
    convergence = OOPConvergence(settings["beta_bounds_deg"][1], orders=orders,
                                 crystal_datum=tuple(settings["crystal_datum"]),
                                 gamma_shift=.317+guard*.27, spin_shift=.173+guard*.39)
    names = spec["baseline"], spec["candidate"]
    shape = tuple(row["power_shape"])
    if variant is not None or development_shape is not None:
        shape = len(parameters), len(energies), len(rays), 2, len(rho_sp)
    nested, blocked = (8, 8) if pole_widths is None else pole_widths

    def new_request(method=backend):
        return LayeredPowder(stack, energies, beam, rays, regions.__getitem__, backend=method,
                            pole_block=nested, blocked_pole_block=blocked)

    request = new_request()
    scope = request.continuous_scope(family, convergence, parameters, request._incident(None, rho_lab))
    resident = None
    preparation = {}

    def prepare():
        nonlocal resident
        if family != "O1" and resident is None:
            start = perf_counter()
            resident = request.prepare_continuous(convergence, **({"coherency": rho_lab} if family == "O2" else {}))
            preparation.update(seconds=perf_counter()-start, resident_bytes=resident.resident_bytes)

    def run(name, registry=None, shifted=False):
        arguments = parameters[::-1].copy() if shifted and len(parameters) > 1 else parameters.copy()
        if shifted and len(arguments) == 1:
            arguments[:, 0] += .25
        if family == "O1":
            result = new_request().run_continuous(convergence, arguments, coherency=rho_lab,
                                                  recipe=name, recipe_registry=registry)
        else:
            prepare()
            field = {"coherency": rho_lab} if family == "O3" else {}
            result = resident.run(arguments, **field, recipe=name, recipe_registry=registry)
        if result.power.shape != shape:
            raise ValueError("OOP physical output axes changed")
        return result.power, result.diagnostics["executed"], result.diagnostics | {"preparation": preparation.copy()}

    def oracle():
        poles, angles, weights = _independent_rule(settings, parameters)
        result = np.zeros(shape)
        for i, energy in enumerate(energies):
            plan = LayeredScattering(stack, energy, beam.k_in, rays)
            for start in range(0, len(poles), 16):
                piece = slice(start, start+16)
                paths = _explicit_paths(plan, regions[energy], poles[piece], angles)
                jones = paths.sum(axis=(-1, -2))
                raw = np.einsum("pmrai,sij,pmraj->pras", jones, rho_sp, jones.conj(), optimize=True)/len(angles)
                result[:, i] += np.einsum("dp,pras->dras", weights[:, piece], raw.real)
        return result

    def path_audit():
        poles, angles, _ = _independent_rule(settings, parameters)
        n = min(5, len(poles))
        p = np.linspace(0, len(poles)-1, n, dtype=int)
        m = angles[::7]
        worst = 0.
        location = {}
        for i, energy in enumerate(energies):
            reference = LayeredScattering(stack, energy, beam.k_in, rays)
            truth = _explicit_paths(reference, regions[energy], poles[p], m)
            plan = LayeredScattering(stack, energy, beam.k_in, rays, backend=backend)
            with plan.backend.context():
                observed = plan.backend.to_host(_blocked_paths(plan, (regions[energy],), poles[p], m))
            discrepancy = observed-truth
            where = np.unravel_index(abs(discrepancy).argmax(), truth.shape)
            relative = abs(discrepancy[where]) / max(1e-300, abs(truth).max())
            if relative >= worst:
                worst = float(relative)
                location = dict(energy_slot=i, indices=list(map(int, where)),
                                real=float(discrepancy[where].real), imaginary=float(discrepancy[where].imag))
        return worst, location

    context = dict(physical_inputs_sha256=digest, role=role, convergence_orders=convergence.orders,
                   physical_output_shape=shape, prep_in_timer=family == "O1", pole_widths=[nested, blocked])
    if variant is not None:
        context.update(canonical_inputs_sha256=digest, variant=variant,
                       physical_inputs_sha256=stable_digest(dict(canonical=digest, variant=variant, scope=scope)))
    return Comparison(names, run, oracle, context, scope=scope,
                      automatic=lambda registry, shifted=False: run("auto", registry, shifted),
                      amplitude_audit=path_audit, prepare=prepare)
