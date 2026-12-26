"""Solid-angle quadrature over active grazing-exit detector footprints."""

import json

import numpy as np
from numpy.polynomial.legendre import leggauss

from .backends import resolve_backend
from .conventions import real_array
from .cuda_memory import cuda_allocation_failure
from .detector import DetectorPanel, _directions, _solid_angle
from .experiments import Beam
from .layered_scattering import LayeredScattering, _array_identity, _coherent_regions, _validate_recipe
from .layers import LayerStack
from .polarization import analyzer_reference, analyzer_weights as validate_analyzer
from .propagation import grazing_born_power, straight_attenuation
from .qualification import recipe_scope, stable_digest
from .qualified_recipes import read_workflow_recipe
from .radial_aperture import RadialAperture


def _pixel_digest(value):
    if value is None:
        return None
    array = np.asarray(value)
    if array.dtype.kind == "O":
        return array.dtype.str, array.shape, stable_digest(array.tolist())
    return _array_identity(array)


def _pixel_panel(panel, roi):
    return {
        "shape": panel.shape, "xyz_mm": _pixel_digest(panel.reference_xyz_mm),
        "basis": [_pixel_digest(panel.u_hat), _pixel_digest(panel.v_hat)], "pitch_mm": _pixel_digest(panel.pitch_mm),
        "reference_pixel": _pixel_digest(panel.reference_pixel), "mask": _pixel_digest(panel.mask),
        "roi": _pixel_digest(roi), "beamstop_deg": panel.beamstop_deg,
    }


def _pixel_regions(groups):
    return [
        [{
            "layer": region.layer, "xyz_A": _pixel_digest(region._positions),
            "local_offsets_A": _pixel_digest(region._offsets), "contrast": _pixel_digest(region._contrast),
            "occupancy": _pixel_digest(region._occupancy), "domain": region._domain_identity(),
            "elastic": [(element, _pixel_digest(weights)) for element, weights in region._elastic_terms],
            "reference_Ainv": region._elastic_reference,
        } for region in _coherent_regions(group)]
        for group in groups
    ]


def pixel_integral_scope(stack, energies_eV, beam, panel, members, *, weights=None, roi=None,
                         analyzer_weights=(1., 1.), analyzer_basis=None, rtol=1e-6, atol_electron2_sr=1e-14,
                         max_order=33, backend="numpy", device=None, ray_block=256, trial_workspace_bytes=256 * 2**20,
                         aperture=None):
    """Fingerprint one exact DWBA pixel integral including its footprint and tolerances."""
    if callable(members):
        return None
    medium = resolve_backend(backend, device)
    energies = np.atleast_1d(real_array(energies_eV, "energies_eV"))
    geometry = stable_digest({
        "energies_eV": _pixel_digest(energies), "beam": _pixel_digest(beam.k_in),
        "panel": _pixel_panel(panel, roi), "rtol": float(rtol), "atol": float(atol_electron2_sr),
        "ray_block": ray_block, "max_order": max_order,
        "aperture": None if aperture is None else aperture.identity(),
        "fields": _pixel_digest(beam.fields([0.])), "coherency": _pixel_digest(beam.coherencies),
        "analyzers": _pixel_digest(analyzer_reference(analyzer_basis)),
        "analyzer_weights": _pixel_digest(validate_analyzer(analyzer_weights)),
    })
    response = stable_digest({
        "layers": [(layer.name, layer.thickness_nm, _pixel_digest(layer.permittivity(energies))) for layer in stack.layers],
        "members": _pixel_regions(members), "weights": _pixel_digest(weights),
    })
    return recipe_scope(medium.name, dict(device=medium.device, precision="complex128", phase_cache=False,
                                         workspace_bytes=trial_workspace_bytes), "layered_pixel_integral", geometry, response)


def _footprint(center, axes, pitch):
    """Intersect the physical pixel rectangle with laboratory z > 0."""
    u, v = pitch / 2
    polygon = np.array([[-u, -v], [u, -v], [u, v], [-u, v]])
    height = center[2] + polygon @ axes[:, 2]
    cut = []
    for i, point in enumerate(polygon):
        j = (i + 1) % len(polygon)
        if height[i] >= 0:
            cut.append(point)
        if (height[i] < 0 < height[j]) or (height[j] < 0 < height[i]):
            fraction = height[i] / (height[i] - height[j])
            cut.append(point + fraction * (polygon[j] - point))
    if len(cut) < 3:
        return np.empty((0, 3, 3)), 0., 0.
    uv = np.asarray(cut)
    ids = np.arange(1, len(uv) - 1)
    triangles = uv[np.column_stack((np.zeros_like(ids), ids, ids + 1))]
    edges = triangles[:, 1:] - triangles[:, :1]
    area = abs(np.linalg.det(edges)).sum() / 2
    xyz = center + triangles @ axes
    # Reuse the detector's exact triangle kernel with a degenerate second triangle.
    angle = _solid_angle(_directions(xyz[:, [0, 1, 2, 2], :])).sum()
    return xyz, min(1., area / np.prod(pitch)), angle


def _quadrature(triangles, order, distance):
    x, w = leggauss(order)
    x = (x + 1) / 2
    abscissa = x[:, None]
    h = triangles[:, 1] - triangles[:, 0]
    k = triangles[:, 2] - triangles[:, 0]
    xyz = (triangles[:, None, None, 0] + abscissa[None, :, :, None] * h[:, None, None, :]
           + ((1 - abscissa) * x)[None, :, :, None] * k[:, None, None, :])
    norm = np.linalg.norm(xyz, axis=-1)
    jacobian = np.linalg.norm(np.cross(h, k), axis=-1)[:, None, None] * distance / norm**3
    omega = jacobian * ((1 - abscissa) * w[:, None] * w[None, :] / 4)
    return (xyz / norm[..., None]).reshape(-1, 3), omega.ravel()


def layered_pixel_integral(
    stack, energies_eV, beam, panel, members, *, weights=None, roi=None,
    analyzer_weights=(1., 1.), analyzer_basis=None, rtol=1e-6, atol_electron2_sr=1e-14,
    max_order=33, backend="numpy", device=None, ray_block=None, recipe="direct",
    trial_workspace_bytes=None,
    propagation="dwba", recipe_registry=None, aperture=None,
):
    """Integrate grazing diffraction power over each selected detector pixel.

    Use the same laboratory geometry, energies and independent member weights
    as layered_panel. This observable integrates electron² per solid-angle
    sample with dΩ equal to the absolute normal projection times dA divided by the cubed distance. The result contains integrated
    power in electron² sr, a solid-angle mean in electron², upper-half-space
    area fraction, exact valid solid angle, and per-pixel convergence and
    mask fields. The mean can be passed to reduce_panel with its valid solid
    angle. A live pixel needs two successive Gauss order checks on the clipped
    footprint. At the cap unresolved signals are NaN with pixel_resolved=False.
    rtol and atol_electron2_sr apply to each analyzer and incident state.

    The exact compact_batch recipe joins nodes from nearby unresolved pixels
    into a ray block and retains separate weighted sums and convergence
    histories for every footprint.
    A resolved RadialAperture restricts the physical pixel before integration.

    Physical pixel clipping supports the planar sample horizon. A nonzero
    angular beamstop needs a different footprint rule and raises ValueError.
    The center-sampled observable remains available through layered_panel.
    """
    if not isinstance(stack, LayerStack) or not isinstance(beam, Beam) or not isinstance(panel, DetectorPanel):
        raise TypeError("stack, beam and panel must use their public types")
    if beam.k_in[2] >= 0 or panel.beamstop_deg != 0:
        raise ValueError("pixel integration requires downward incidence and a zero angular beamstop")
    if aperture is not None and (not isinstance(aperture, RadialAperture) or aperture.method != "resolved"):
        raise ValueError("pixel integration requires a resolved RadialAperture")
    ceilings = {key: value for key, value in (("ray_block", ray_block), ("trial_workspace_bytes", trial_workspace_bytes))
                if value is not None}
    ray_block = 256 if ray_block is None else ray_block
    trial_workspace_bytes = 256*2**20 if trial_workspace_bytes is None else trial_workspace_bytes
    _validate_recipe("compact" if recipe == "compact_batch" else recipe, trial_workspace_bytes)
    if propagation not in ("dwba", "born", "straight"):
        raise ValueError("propagation must be dwba, born or straight")
    if propagation != "dwba" and recipe != "direct":
        raise ValueError("Born and straight paths require the direct recipe")
    if recipe_registry is not None and recipe != "auto":
        raise ValueError("recipe_registry requires recipe='auto'")
    if type(ray_block) is not int or ray_block < 1:
        raise ValueError("ray_block must be a positive integer")
    if type(max_order) is not int or max_order < 3:
        raise ValueError("max_order must be an integer of at least three")
    relative, absolute = real_array([rtol, atol_electron2_sr], "pixel tolerances")
    if relative < 0 or absolute < 0 or (relative == 0 and absolute == 0):
        raise ValueError("pixel tolerances must be nonnegative with at least one positive")
    transmission = validate_analyzer(analyzer_weights)
    roi = None if roi is None else np.array(roi, copy=True)
    if weights is not None:
        weights = np.array(weights, copy=True)
    geometry = panel.geometry(beam, energies_eV, roi=roi)
    fields, coherency = beam.fields([0.]), beam.coherencies
    states = len(fields) if fields is not None else len(coherency)
    energies = geometry.energy_eV.values
    fixed = None if callable(members) else tuple(_coherent_regions(group) for group in members)
    medium = resolve_backend(backend, device)
    if recipe == "auto":
        scope = None
        if recipe_registry is not None and fixed is not None and geometry.valid.any():
            scope = pixel_integral_scope(
                stack, energies, beam, panel, fixed, weights=weights, roi=roi,
                analyzer_weights=analyzer_weights, analyzer_basis=analyzer_basis, rtol=relative, atol_electron2_sr=absolute,
                max_order=max_order, backend=backend, device=device, ray_block=ray_block,
                trial_workspace_bytes=trial_workspace_bytes, aperture=aperture,
            )
        tuning = {}
        recipe = read_workflow_recipe(recipe_registry, scope, allowed={"compact_batch"}, default="compact",
                                      medium=medium, tuning=tuning, cuda_family="I", cuda_ceilings=ceilings)
        if recipe == "compact_batch" and medium.name == "cupy":
            effective = dict(ray_block=ray_block, trial_workspace_bytes=trial_workspace_bytes) | tuning
            try:
                return layered_pixel_integral(
                    stack, energies, beam, panel, fixed, weights=weights, roi=roi, analyzer_weights=transmission,
                    analyzer_basis=analyzer_basis, rtol=relative, atol_electron2_sr=absolute, max_order=max_order,
                    backend=backend, device=device, recipe=recipe, propagation=propagation, aperture=aperture,
                    **effective,
                )
            except Exception as error:
                if not cuda_allocation_failure(medium, error):
                    raise
            with medium.context():
                medium.xp.get_default_memory_pool().free_all_blocks()
            recipe = "compact"
    if aperture is not None and len(energies) > 1:
        import xarray as xr

        products = [layered_pixel_integral(
            stack, [energy], beam, panel, fixed if fixed is not None else members, weights=weights, roi=roi,
            analyzer_weights=transmission, analyzer_basis=analyzer_basis, rtol=relative, atol_electron2_sr=absolute,
            max_order=max_order, backend=backend, device=device, recipe=recipe, propagation=propagation,
            trial_workspace_bytes=trial_workspace_bytes, ray_block=ray_block, aperture=aperture,
        ) for energy in energies]
        combined = xr.concat(products, dim="scan", coords="minimal", data_vars="all", compat="override")
        provenance = json.loads(combined.attrs["provenance_json"])
        counts = {}
        for product in products:
            for route, count in json.loads(product.attrs["provenance_json"])["executed_group_tiles"].items():
                counts[route] = counts.get(route, 0)+count
        provenance["executed_group_tiles"] = counts
        return combined.assign_coords(scan=np.arange(len(energies))).assign_attrs(provenance_json=json.dumps(provenance))
    window = None if aperture is None else aperture.prepare(panel, beam, energies[0], roi=roi)
    batched = recipe == "compact_batch"
    solve_recipe = "compact" if batched else recipe
    shape = (len(energies), *panel.shape)
    power = np.full((*shape, 2, states), np.nan)
    errors = np.full_like(power, np.nan)
    fraction = np.zeros(panel.shape)
    angle = np.zeros(panel.shape)
    orders = np.zeros(shape, int)
    resolved = np.zeros(shape, bool)
    axes = np.stack([panel.u_hat, panel.v_hat])
    distance = np.cross(*axes) @ panel.reference_xyz_mm
    groups = [fixed] * len(energies)
    incident = [None] * len(energies)
    routes = {}
    attenuation = [straight_attenuation(stack, energy) if propagation == "straight" else None for energy in energies]
    tested_orders = np.unique([o for o in (1, 2, 3, 5, 9, 17, 25, 33, max_order) if o <= max_order])
    def evaluate(scan, rays):
        if groups[scan] is None:
            groups[scan] = tuple(_coherent_regions(group) for group in members(float(energies[scan])))
        if propagation == "dwba":
            if incident[scan] is None:
                calc = incident[scan] = LayeredScattering(
                    stack, energies[scan], beam.k_in, rays, backend=backend,
                    device=device, recipe=solve_recipe, trial_workspace_bytes=trial_workspace_bytes,
                )
            else:
                calc = incident[scan]._with_rays(rays)
            value = calc.population(groups[scan], weights=weights, fields=fields, coherency=coherency,
                                    analyzer_basis=analyzer_basis)
            for method, count in calc.population_recipes.items():
                executed = "compact_batch" if batched and method == "compact" else method
                routes[executed] = routes.get(executed, 0)+count
        else:
            with medium.context():
                value = grazing_born_power(medium, stack, energies[scan], beam, rays, groups[scan],
                                          weights, analyzer_basis, attenuation[scan])
            routes[propagation] = routes.get(propagation, 0)+1
        with medium.context():
            return medium.to_host(value)

    def rule(pixel, triangles, order):
        crossing = None if window is None else window._boundary.get(pixel)
        return _quadrature(triangles, int(order), distance) if crossing is None else crossing.quadrature(int(order))

    footprints = {}
    for v, u in np.argwhere(geometry.roi.values):
        triangles, fraction[v, u], angle[v, u] = _footprint(geometry.position_xyz_mm.values[v, u], axes, panel.pitch_mm)
        if window is not None:
            angle[v, u] = window.accepted_solid_angle_sr[v, u]
        if angle[v, u] == 0 or panel.mask[v, u]:
            continue
        if batched:
            footprints[v, u] = triangles
            continue
        previous = None
        stable = np.zeros(len(energies), int)
        for order in tested_orders:
            rays, omega = rule((v, u), triangles, order)
            signals = np.zeros((len(energies), 2, states))
            for scan in np.flatnonzero(~resolved[:, v, u]):
                orders[scan, v, u] = order
                for start in range(0, len(omega), ray_block):
                    block = slice(start, start + ray_block)
                    signals[scan] += np.einsum("r,rce->ce", omega[block], evaluate(scan, rays[block]))
                if previous is None:
                    continue
                delta = signals[scan] - previous[scan]
                errors[scan, v, u] = delta
                threshold = absolute + relative * abs(signals[scan])
                stable[scan] = stable[scan] + 1 if np.all(abs(delta) <= threshold) else 0
                if stable[scan] >= 2:
                    power[scan, v, u] = signals[scan]
                    resolved[scan, v, u] = True
            if resolved[:, v, u].all():
                break
            previous = signals
    if batched:
        for scan in range(len(energies)):
            pending = list(footprints)
            previous = np.full(power.shape[1:], np.nan)
            stable = np.zeros(panel.shape, dtype=int)
            for order in tested_orders:
                if not pending:
                    break
                size = max(1, ray_block//(3*order**2))
                live = []
                for start in range(0, len(pending), size):
                    pixels = pending[start:start+size]
                    nodes = [rule(pixel, footprints[pixel], order) for pixel in pixels]
                    rays = np.concatenate([pair[0] for pair in nodes])
                    signal = np.concatenate([evaluate(scan, rays[i:i+ray_block]) for i in range(0, len(rays), ray_block)])
                    offset = 0
                    for (v, u), (_, omega) in zip(pixels, nodes, strict=True):
                        last = offset+len(omega)
                        value = np.einsum("r,rce->ce", omega, signal[offset:last])
                        offset = last
                        orders[scan, v, u] = order
                        delta = value-previous[v, u]
                        errors[scan, v, u] = delta
                        stable[v, u] = stable[v, u] + 1 if np.all(abs(delta) <= absolute+relative*abs(value)) else 0
                        previous[v, u] = value
                        if stable[v, u] >= 2:
                            power[scan, v, u] = value
                            resolved[scan, v, u] = True
                        else:
                            live.append((v, u))
                pending = live
    illuminated = np.broadcast_to(angle > 0, shape)
    active = illuminated & geometry.detector_active.values & geometry.roi.values
    geometry = geometry.assign_coords(analyzer=["s", "p"], incident=np.arange(states))
    if propagation == "dwba":
        ambient = np.sqrt(stack.layers[0].permittivity(energies)[..., 0].real)
        for name in ("q_lab_xyz", "q_lab_corners_xyz", "q_z", "q_parallel"):
            x = geometry.coords[name]
            geometry = geometry.assign_coords({name: x.copy(data=x.values * ambient.reshape((-1,) + (1,) * (x.ndim - 1)))})
    dims = ("scan", "v", "u")
    total = np.einsum("...ce,c->...e", power, transmission)
    mean = total / np.where(angle > 0, angle, 1.)[None, :, :, None]
    result = geometry.assign(
        valid=(dims, resolved),
        support=(dims, resolved),
        illuminated=(dims, illuminated),
        pixel_active=(dims, active),
        pixel_resolved=(dims, resolved),
        pixel_order=(dims, orders),
        pixel_signed_change=(dims + ("analyzer", "incident"), errors, {"units": "electron^2 sr"}),
        pixel_valid_area_fraction=(("v", "u"), fraction, {"units": "1"}),
        pixel_full_solid_angle_sr=geometry.solid_angle_sr,
        solid_angle_sr=(("v", "u"), angle, {"units": "sr"}),
        I_pixel_analyzed=(dims + ("analyzer", "incident"), power, {"units": "electron^2 sr"}),
        I_pixel_solid_angle=(dims + ("incident",), total, {"units": "electron^2 sr"}),
        I_raw=(dims + ("incident",), mean, {"units": "electron^2", "statistic": "solid-angle weighted mean"}),
    )
    if window is not None:
        result = result.assign(
            aperture_accepted_fraction=(("v", "u"), window.accepted_fraction, {"units": "1"}),
            aperture_lost_solid_angle_sr=(("v", "u"), window.lost_solid_angle_sr, {"units": "sr"}),
            aperture_center_selected=(("v", "u"), window.center_selected),
            aperture_geometry_residual=(("v", "u"), window.relative_area_residual, {"units": "1"}),
        )
    result.attrs["provenance_json"] = json.dumps(dict(solver=propagation, schema_version=1, observable="pixel_integral",
                                                     recipe=recipe, backend=backend, executed_group_tiles=routes,
                                                     rtol=relative,
                                                     atol_electron2_sr=absolute, max_order=max_order,
                                                     aperture=None if aperture is None else aperture.identity(),
                                                     ray_block=ray_block, trial_workspace_bytes=trial_workspace_bytes))
    return result
