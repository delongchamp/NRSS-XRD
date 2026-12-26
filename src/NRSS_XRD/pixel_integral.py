"""Solid-angle quadrature over active grazing-exit detector footprints."""

import json

import numpy as np
from numpy.polynomial.legendre import leggauss

from .backends import resolve_backend
from .conventions import real_array
from .detector import DetectorPanel, _directions, _solid_angle
from .experiments import Beam
from .layered_scattering import LayeredScattering, _validate_recipe
from .layers import LayerStack
from .polarization import analyzer_weights as validate_analyzer
from .propagation import grazing_born_power, straight_attenuation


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
    max_order=33, backend="numpy", device=None, ray_block=256, recipe="direct",
    trial_workspace_bytes=256 * 2**20,
    propagation="dwba",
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

    Physical pixel clipping supports the planar sample horizon. A nonzero
    angular beamstop needs a different footprint rule and raises ValueError.
    The center-sampled observable remains available through layered_panel.
    """
    if not isinstance(stack, LayerStack) or not isinstance(beam, Beam) or not isinstance(panel, DetectorPanel):
        raise TypeError("stack, beam and panel must use their public types")
    if beam.k_in[2] >= 0 or panel.beamstop_deg != 0:
        raise ValueError("pixel integration requires downward incidence and a zero angular beamstop")
    _validate_recipe(recipe, trial_workspace_bytes)
    if propagation not in ("dwba", "born", "straight"):
        raise ValueError("propagation must be dwba, born or straight")
    if propagation != "dwba" and recipe != "direct":
        raise ValueError("Born and straight paths require the direct recipe")
    if recipe == "auto":
        raise ValueError("pixel integration requires an explicit exact recipe")
    if type(ray_block) is not int or ray_block < 1:
        raise ValueError("ray_block must be a positive integer")
    if type(max_order) is not int or max_order < 3:
        raise ValueError("max_order must be an integer of at least three")
    relative, absolute = real_array([rtol, atol_electron2_sr], "pixel tolerances")
    if relative < 0 or absolute < 0 or (relative == 0 and absolute == 0):
        raise ValueError("pixel tolerances must be nonnegative with at least one positive")
    transmission = validate_analyzer(analyzer_weights)
    geometry = panel.geometry(beam, energies_eV, roi=roi)
    fields, coherency = beam.fields([0.]), beam.coherencies
    states = len(fields) if fields is not None else len(coherency)
    energies = geometry.energy_eV.values
    shape = (len(energies), *panel.shape)
    power = np.full((*shape, 2, states), np.nan)
    errors = np.full_like(power, np.nan)
    fraction = np.zeros(panel.shape)
    angle = np.zeros(panel.shape)
    orders = np.zeros(shape, int)
    resolved = np.zeros(shape, bool)
    axes = np.stack([panel.u_hat, panel.v_hat])
    distance = np.cross(*axes) @ panel.reference_xyz_mm
    groups = tuple(tuple(members(float(energy))) for energy in energies) if callable(members) else (tuple(members),) * len(energies)
    medium = resolve_backend(backend, device)
    incident = [None] * len(energies)
    routes = {}
    attenuation = [straight_attenuation(stack, energy) if propagation == "straight" else None for energy in energies]
    tested_orders = np.unique([o for o in (1, 2, 3, 5, 9, 17, 25, 33, max_order) if o <= max_order])
    for v, u in np.argwhere(geometry.roi.values):
        triangles, fraction[v, u], angle[v, u] = _footprint(geometry.position_xyz_mm.values[v, u], axes, panel.pitch_mm)
        if not angle[v, u] or panel.mask[v, u]:
            continue
        previous = None
        stable = np.zeros(len(energies), int)
        for order in tested_orders:
            rays, omega = _quadrature(triangles, int(order), distance)
            signals = np.zeros((len(energies), 2, states))
            for scan in np.flatnonzero(~resolved[:, v, u]):
                orders[scan, v, u] = order
                for start in range(0, len(omega), ray_block):
                    block = slice(start, start + ray_block)
                    if propagation == "dwba":
                        if incident[scan] is None:
                            calc = incident[scan] = LayeredScattering(
                                stack, energies[scan], beam.k_in, rays[block], backend=backend,
                                device=device, recipe=recipe, trial_workspace_bytes=trial_workspace_bytes,
                            )
                        else:
                            calc = incident[scan]._with_rays(rays[block])
                        value = calc.population(groups[scan], weights=weights, fields=fields, coherency=coherency,
                                                analyzer_basis=analyzer_basis)
                        for method, count in calc.population_recipes.items():
                            routes[method] = routes.get(method, 0)+count
                    else:
                        with medium.context():
                            value = grazing_born_power(medium, stack, energies[scan], beam, rays[block], groups[scan],
                                                       weights, analyzer_basis, attenuation[scan])
                        routes[propagation] = routes.get(propagation, 0)+1
                    with medium.context():
                        signals[scan] += np.einsum("r,rce->ce", omega[block], medium.to_host(value))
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
    result.attrs["provenance_json"] = json.dumps(dict(solver=propagation, schema_version=1, observable="pixel_integral",
                                                     recipe=recipe, backend=backend, executed_group_tiles=routes,
                                                     rtol=relative,
                                                     atol_electron2_sr=absolute, max_order=max_order))
    return result
