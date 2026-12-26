"""Explicit finite-object Born projection onto a fixed physical panel."""

from dataclasses import dataclass
import json
from time import perf_counter
from types import MappingProxyType

import numpy as np

from .aperture import PanelAperture
from .conventions import frozen, wavelength_A
from .domains import shape_amplitude
from .isolated_lines import line_coordinates, line_metadata, signed_line_power
from .polarization import outgoing_analyzers
from .results import DiffractionResult
from .solvers import direct_amplitudes
from .tracking import project_fields


@dataclass(frozen=True, slots=True)
class PanelPreparation:
    """Read-only lab ray and analyzer arrays captured during preparation."""

    coords: object
    illuminated: np.ndarray
    detector_active: np.ndarray
    roi: np.ndarray
    solid_angle: np.ndarray
    outgoing: np.ndarray
    analyzer_attrs: object
    fields: np.ndarray | None
    aperture: PanelAperture | None


def prepare_panel(experiment, beam, energies, angles):
    """Resolve unchanged pixel positions and polarization bases for each live ray."""
    geometry = experiment.panel.geometry(beam, energies, roi=experiment.roi)
    aperture = None
    solid = geometry.solid_angle_sr.values
    roi = geometry.roi.values
    illuminated = geometry.illuminated.values
    if experiment.lines is not None:
        from .detector import _directions, _solid_angle

        aperture = experiment.aperture or PanelAperture(experiment.panel, roi=experiment.roi)
        roi = aperture.roi
        points = aperture.corner_points(aperture.u_intervals_mm[None, :, :], aperture.v_intervals_mm[:, None, :])
        solid = np.where(aperture.support, _solid_angle(_directions(points)), 0.)
        illuminated = np.broadcast_to(solid > 0, illuminated.shape)
    rays = geometry.k_out_unit.values
    outgoing, attrs = outgoing_analyzers(beam.k_in, rays, experiment.analyzer_basis, default="scattering_plane")
    fields = beam.fields(angles)
    coords = MappingProxyType({
        name: (value.dims, frozen(value.values), dict(value.attrs))
        for name, value in geometry.coords.items()
    })
    return PanelPreparation(
        coords, frozen(illuminated), frozen(geometry.detector_active.values), frozen(roi),
        frozen(solid), frozen(outgoing), MappingProxyType(attrs),
        None if fields is None else frozen(fields), aperture,
    )


def _panel_scatter(plan, q, scan, crystal_to_lab, sample_to_lab):
    """Sum the signed crystal motif and its responses in their declared frames."""
    xp = plan.backend.xp
    q_crystal = q @ crystal_to_lab
    direct = plan._direct_inputs
    parameters = (plan.backend, direct.positions, direct.occupancy, direct.displacement, q_crystal)
    config = (plan.options["precision"], plan.options["workspace_bytes"])
    factors = direct.factors[scan:scan + 1]
    contraction = plan.options["contraction"]
    amplitude = direct_amplitudes(*parameters, factors, *config, direct.f0_model,
                                  scalar_groups=direct.scalar_groups, contraction=contraction)[0]
    if amplitude.ndim == 1:
        result = amplitude[:, None, None] * xp.eye(3, dtype=amplitude.dtype)
    else:
        result = crystal_to_lab @ amplitude @ crystal_to_lab.T
    for name, responses in direct.frame_factors.items():
        fixed = direct_amplitudes(*parameters, responses[scan:scan + 1], *config, contraction=contraction)[0]
        result += fixed if name == "lab" else sample_to_lab @ fixed @ sample_to_lab.T
    if plan.experiment.domain is not None:
        result *= shape_amplitude(xp, q_crystal, plan.experiment.domain)[:, None, None]
    return result


def grain_power(plan, q, scan, outgoing, fields, density, sample, rotations, available):
    """Accumulate finite-grain powers in a common lab frame on one scan slot."""
    xp = plan.backend.xp
    n_incident = len(density) if fields is None else len(fields)
    result = xp.zeros((len(q), 2, n_incident), dtype=q.dtype)
    for pose in available:
        lab = _panel_scatter(plan, q, scan, rotations[pose], sample)
        _, grain = project_fields(xp, lab, outgoing, fields, density)
        result += plan.texture.weights[pose] * grain
    return result


def run_panel(plan):
    """Evaluate each scan's live q rows and average only grain intensities."""
    started = perf_counter()
    backend = plan.backend
    xp = backend.xp
    config = plan.panel_geometry
    experiment = plan.experiment
    coverage = plan.texture.coverage
    panel_shape = experiment.panel.shape
    dims = ("scan", "v", "u")
    fields = config.fields
    coherencies = plan.beam.coherencies
    n_incident = len(coherencies) if fields is None else len(fields)
    real = xp.float64 if plan.options["precision"] == "double" else xp.float32
    complex_dtype = xp.complex128 if plan.options["precision"] == "double" else xp.complex64
    support = config.illuminated & config.roi & (coverage > 0)
    live_mask = support & config.detector_active
    masked_inputs = np.any(support & ~live_mask)
    lines = experiment.lines
    with backend.context():
        analyzer = xp.asarray(config.outgoing.reshape(-1, 2, 3), dtype=real)
        solid_angle = xp.asarray(config.solid_angle, dtype=real)
        fields_native = None if fields is None else xp.asarray(fields, dtype=complex_dtype)
        density = None if coherencies is None else xp.asarray(coherencies, dtype=complex_dtype)
        measured = xp.full((len(plan.energies), np.prod(panel_shape), 2, n_incident), xp.nan, dtype=real)
        sample = xp.asarray(experiment.specimen_rotation, dtype=real)
        rotation = sample @ xp.asarray(plan.texture.rotations, dtype=real)
        available = np.flatnonzero(plan.texture.valid & (plan.texture.weights > 0))
        if lines is not None:
            line_integrals, by_order = _integrate_panel_lines(
                plan, support, live_mask, solid_angle, fields_native, density, sample, rotation, available,
            )
            means = line_integrals / xp.where(solid_angle > 0, solid_angle, 1.)[..., None, None]
            measured = means.reshape(measured.shape)
        for scan, computed in enumerate(support if lines is None else ()):
            pixel = np.flatnonzero(computed)
            if not len(pixel):
                continue
            indices = xp.asarray(pixel)
            q_lab = xp.asarray(plan.q_xyz[scan].reshape(-1, 3)[pixel], dtype=real)
            outgoing = analyzer[indices]
            measured[scan, indices] = grain_power(
                plan, q_lab, scan, outgoing, fields_native, density, sample, rotation, available,
            )
        measured = measured.reshape((len(plan.energies), *panel_shape, 2, n_incident))
        transmission = xp.asarray(experiment.analyzer_weights, dtype=real)
        total = xp.einsum("...ab,a->...b", measured, transmission)
        live = xp.asarray(live_mask)
        reported = xp.where(live[..., None], total, xp.nan) if masked_inputs else total
        if masked_inputs:
            measured = xp.where(live[..., None, None], measured, xp.nan)
        variables = {
            "valid": (dims, live, {}),
            "support": (dims, xp.asarray(support), {}),
            "illuminated": (dims, xp.asarray(config.illuminated), {}),
            "detector_active": (("v", "u"), xp.asarray(config.detector_active), {}),
            "roi": (("v", "u"), xp.asarray(config.roi), {}),
            "solid_angle_sr": (("v", "u"), solid_angle, {"units": "sr"}),
            "analyzer_basis_xyz": (("v", "u", "analyzer", "xyz"),
                                   analyzer.reshape((*panel_shape, 2, 3)), dict(config.analyzer_attrs)),
            "I_analyzed": (dims + ("analyzer", "incident"), measured, {"units": "electron^2"}),
            "I_raw": (dims + ("incident",), reported, {"units": "electron^2"}),
            "I_pixel_solid_angle": (dims + ("incident",), reported * solid_angle[..., None], {"units": "electron^2 sr"}),
        }
        if lines is not None:
            integral = xp.where(live[..., None, None], line_integrals, xp.nan)
            variables.update(
                I_analyzed_integral=(dims + ("analyzer", "incident"), integral, {"units": "electron^2 sr"}),
                I_line_analyzed_integral=(("scan", "reflection", "analyzer", "incident"), by_order,
                                          {"units": "electron^2 sr", "measure": "live panel aperture"}),
                I_pixel_solid_angle=(dims + ("incident",), xp.einsum("...ab,a->...b", integral, transmission),
                                     {"units": "electron^2 sr"}),
            )
        if masked_inputs:
            variables["I_psf_input"] = (dims + ("incident",), total, {"units": "electron^2"})
        if experiment.normalize_at_eV is not None:
            matches = np.flatnonzero(plan.energies == experiment.normalize_at_eV)
            if len(matches) != 1:
                raise ValueError("normalize_at_eV must occur exactly once within Energies")
            denominator = reported[matches[0]]
            valid = denominator > 0
            normalized = xp.where(valid, reported / xp.where(valid, denominator, 1), xp.nan)
            variables["I_norm"] = (dims + ("incident",), normalized, {"units": "1", "reference_eV": experiment.normalize_at_eV})
        backend.synchronize()
    coords = {
        **config.coords,
        "analyzer": ["s", "p"], "analyzer_transmission": ("analyzer", experiment.analyzer_weights),
        "incident": np.arange(n_incident), "texture_coverage": ((), coverage),
    }
    if fields is not None:
        coords["incident_jones_xyz"] = (("incident", "xyz"), fields)
    else:
        coords.update(cartesian_out=["x", "y", "z"], cartesian_in=["x", "y", "z"])
        variables["incident_coherency_xyz"] = (("incident", "cartesian_out", "cartesian_in"), density, {"frame": "laboratory"})
    metadata = json.loads(plan.metadata_json)
    if lines is not None:
        coords.update(line_coordinates(plan))
        metadata["isolated_lines"] = line_metadata(plan)
        metadata["panel_quadrature_order"] = lines.panel_quadrature_order
        if lines.panel_rtol is not None:
            metadata["panel_refinement"] = dict(relative_tolerance=lines.panel_rtol, max_order=lines.panel_max_order)
    metadata["timings_s"]["solve"] = perf_counter() - started
    return DiffractionResult(variables, coords, json.dumps(metadata, sort_keys=True), backend)


def _integrate_panel_lines(plan, support, live, solid_angle, fields, density, sample, rotations, available):
    """Integrate outgoing solid angle in planar coordinates inside each pixel."""
    lines = plan.experiment.lines
    xp = plan.backend.xp
    arguments = (plan, support, live, solid_angle, fields, density, sample, rotations, available)
    order = lines.panel_quadrature_order
    result = _panel_line_order(order, *arguments)
    if lines.panel_rtol is None or not np.any(support):
        return result
    axes = tuple(range(support.ndim))
    while order < lines.panel_max_order:
        order = min(lines.panel_max_order, order + max(1, order//2))
        finer = _panel_line_order(order, *arguments)
        left, per_order = result
        right, finer_per_order = finer
        peak = xp.max(xp.where(xp.isfinite(right), abs(right), 0.), axis=axes)
        enough = xp.where(xp.isfinite(right), abs(left-right) <= lines.panel_rtol*peak, True)
        line_ok = xp.all(abs(per_order-finer_per_order) <= lines.panel_rtol*abs(finer_per_order))
        if bool(xp.all(enough) & line_ok):
            return finer
        result = finer
    first = np.argwhere(~plan.backend.to_host(enough))
    location = first[0].tolist() if len(first) else "signed line integral"
    raise ArithmeticError(f"isolated-line panel integration exhausted order {order} at {location}")


def _panel_line_order(order, plan, support, live, solid_angle, fields, density, sample, rotations, available):
    aperture = plan.panel_geometry.aperture
    panel = aperture.panel
    xp = plan.backend.xp
    real = solid_angle.dtype
    node, weight = np.polynomial.legendre.leggauss(order)
    u_node, v_node = np.meshgrid(node, node)
    u_node, v_node = u_node.ravel(), v_node.ravel()
    weights = np.outer(weight, weight).ravel()
    distance = np.cross(panel.u_hat, panel.v_hat) @ panel.reference_xyz_mm
    n_fields = len(density) if fields is None else len(fields)
    n_orders = len(plan.reflections.hkl)
    values = xp.full((len(plan.energies), np.prod(panel.shape), 2, n_fields), xp.nan, dtype=real)
    by_order = xp.zeros((len(plan.energies), n_orders, 2, n_fields), dtype=real)
    block_bytes = len(weights) * max(1, n_orders) * 2 * n_fields * real.itemsize
    block = max(1, min(16384 // len(weights), plan.options["workspace_bytes"] // block_bytes))
    for scan, pixels in enumerate(support):
        k = 2*np.pi / wavelength_A(plan.energies[scan])
        ids = np.flatnonzero(pixels.ravel())
        for start in range(0, len(ids), block):
            index = ids[start:start + block]
            v, u = np.unravel_index(index, panel.shape)
            u_interval, v_interval = aperture.u_intervals_mm[u], aperture.v_intervals_mm[v]
            du, dv = np.diff(u_interval), np.diff(v_interval)
            u_mm = u_interval.mean(axis=-1, keepdims=True) + du*u_node/2
            v_mm = v_interval.mean(axis=-1, keepdims=True) + dv*v_node/2
            points = panel.reference_xyz_mm + u_mm[..., None]*panel.u_hat + v_mm[..., None]*panel.v_hat
            dist = np.linalg.norm(points, axis=-1)
            rays = (points / dist[..., None]).reshape(-1, 3)
            analyzer, _ = outgoing_analyzers(
                plan.beam.k_in, rays, plan.experiment.analyzer_basis, default="scattering_plane",
            )
            powers = signed_line_power(
                plan, xp.asarray(k * (rays - plan.beam.k_in), dtype=real), scan,
                xp.asarray(analyzer, dtype=real), fields, density, sample, rotations, available,
            )
            omega = xp.asarray(weights * du * dv * distance / (4 * dist**3), dtype=real)
            integrated = xp.einsum("hpqai,pq->hpai", powers.reshape(n_orders, len(index), len(weights), 2, n_fields), omega)
            values[scan, index] = integrated.sum(axis=0)
            by_order[scan] += integrated[:, live[scan].ravel()[index]].sum(axis=1)
    return values.reshape((*support.shape, 2, n_fields)), by_order
