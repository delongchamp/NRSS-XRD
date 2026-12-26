"""Finite-object powder rays, detector sectors, and scalar Debye reference."""

from dataclasses import dataclass
import json
from time import perf_counter
from types import MappingProxyType

import numpy as np

from .aperture import polar_aperture_nodes
from .conventions import frozen, real_array, unit_vector, wavelength_A
from .isolated_lines import line_coordinates, line_metadata, signed_line_power
from .line_aperture import integrate_signed_apertures, panel_support_planes
from .panel_solve import grain_power
from .polarization import outgoing_analyzers, transverse_frame
from .results import DiffractionResult


@dataclass(frozen=True, slots=True, eq=False)
class PowderGrid:
    """Frozen specification of a beam-centered aperture or an explicit ray list."""

    rays: np.ndarray | None = None
    radial: np.ndarray | None = None
    azimuth: np.ndarray | None = None
    zero: np.ndarray | None = None
    radial_order: int | None = None
    azimuth_order: int | None = None
    fixed_quadrature: bool = True

    @classmethod
    def directions(cls, k_out):
        rays = np.atleast_2d(real_array(k_out, "k_out"))
        if rays.ndim != 2 or rays.shape[1] != 3 or not len(rays):
            raise ValueError("k_out must have shape (ray, 3)")
        if not np.allclose(np.linalg.norm(rays, axis=-1), 1., rtol=0., atol=1e-12):
            raise ValueError("k_out must contain outgoing unit directions")
        return cls(rays=frozen(rays / np.linalg.norm(rays, axis=-1, keepdims=True)))

    @classmethod
    def bins(cls, radial, azimuth, zero, radial_order, azimuth_order, *, fixed_quadrature=True):
        radial = real_array(radial, "radial_edges_Ainv")
        azimuth = real_array(azimuth, "azimuth_edges_rad")
        for edges in (radial, azimuth):
            if edges.ndim != 1 or len(edges) < 2 or np.any(np.diff(edges) <= 0):
                raise ValueError("powder edges must be increasing one-dimensional vectors")
        if radial[0] < 0 or azimuth[-1] - azimuth[0] > 2*np.pi:
            raise ValueError("powder bins need nonnegative q and an azimuth span of at most 2π")
        for order in (radial_order, azimuth_order):
            if isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer)) or order < 1:
                raise ValueError("powder quadrature orders must be positive integers")
        return cls(radial=frozen(radial), azimuth=frozen(azimuth), zero=frozen(unit_vector(zero, "azimuth_zero")),
                   radial_order=int(radial_order), azimuth_order=int(azimuth_order), fixed_quadrature=fixed_quadrature)


@dataclass(frozen=True, slots=True, eq=False)
class PowderPreparation:
    """Laboratory directions, response-independent quadrature and calibrated bases."""

    q_lab_Ainv: np.ndarray
    rays: np.ndarray
    outgoing: np.ndarray
    analyzer_attrs: dict
    fields: np.ndarray | None
    weights: np.ndarray | None = None
    accepted_omega: np.ndarray | None = None
    requested_omega: np.ndarray | None = None
    azimuth_zero: np.ndarray | None = None


def prepare_powder(experiment, beam, energies, angles):
    """Construct vacuum Ewald rays and integrate on x = q²/(2k²), phi."""
    grid = experiment.powder_grid
    k = 2*np.pi / wavelength_A(energies)
    values = beam.fields(angles)
    fields = None if values is None else frozen(values)
    if grid.rays is not None:
        outgoing, attrs = outgoing_analyzers(beam.k_in, grid.rays, experiment.analyzer_basis, default="scattering_plane")
        q = k[:, None, None] * (grid.rays - beam.k_in)
        return PowderPreparation(frozen(q), grid.rays, frozen(outgoing), MappingProxyType(attrs), fields)

    e1, e2 = transverse_frame(beam.k_in, grid.zero)
    mu, wmu = np.polynomial.legendre.leggauss(grid.radial_order)
    phi, wphi = np.polynomial.legendre.leggauss(grid.azimuth_order)
    phi_width = np.diff(grid.azimuth)
    u = grid.azimuth[:-1, None] + phi_width[:, None]*(1 + phi)/2
    plane = np.cos(u)[..., None]*e1 + np.sin(u)[..., None]*e2
    with np.errstate(over="ignore"):
        radius = grid.radial[None, :] / k[:, None]
        nominal = .5 * np.diff(radius, axis=1) * (radius[:, 1:] + radius[:, :-1])
        wanted = nominal[:, :, None] * phi_width
    if not np.isfinite(wanted).all() or np.any(wanted <= 0):
        raise ValueError("powder bins must have positive representable angular measure at every energy")
    if experiment.aperture is not None:
        entries = [
            polar_aperture_nodes(experiment.aperture, wave, beam.k_in, (e1, e2), grid.radial, grid.azimuth,
                                 grid.radial_order, grid.azimuth_order) for wave in k
        ]
        count = max(weights.shape[-1] for _, weights in entries)
        weights = np.zeros((*wanted.shape, count))
        rays = np.broadcast_to(beam.k_in, (*weights.shape, 3)).copy()
        for scan, (direction, measure) in enumerate(entries):
            width = measure.shape[-1]
            weights[scan, ..., :width] = measure
            rays[scan, ..., :width, :] = direction.reshape(*measure.shape, 3)
        rays = rays.reshape(len(k), -1, 3)
        q = k[:, None, None] * (rays - beam.k_in)
        outgoing, attrs = outgoing_analyzers(beam.k_in, rays, experiment.analyzer_basis, default="scattering_plane")
        return PowderPreparation(
            frozen(q), frozen(rays), frozen(outgoing), MappingProxyType(attrs), fields,
            frozen(weights), frozen(weights.sum(axis=-1)), frozen(wanted), frozen(e1),
        )
    clipped = np.minimum(radius, 2.)
    lower = .5 * clipped[:, :-1]**2
    width = .5 * np.diff(clipped, axis=1) * (clipped[:, 1:] + clipped[:, :-1])
    omega = width[:, :, None] * phi_width
    x = lower[..., None] + width[..., None]*(1 + mu)/2
    latitude = np.sqrt(np.maximum(0., x*(2-x)))
    rays = ((1-x)[:, :, None, :, None, None]*beam.k_in
            + latitude[:, :, None, :, None, None]*plane[None, None, :, None, :, :])
    rays = rays.reshape(len(k), -1, 3)
    q = k[:, None, None] * (rays - beam.k_in)
    weights = (omega[..., None, None] * wmu[:, None] * wphi / 4).reshape(*omega.shape, -1)
    outgoing, attrs = outgoing_analyzers(beam.k_in, rays, experiment.analyzer_basis, default="scattering_plane")
    return PowderPreparation(frozen(q), frozen(rays), frozen(outgoing), MappingProxyType(attrs), fields,
                             frozen(weights), frozen(omega), frozen(wanted), frozen(e1))


def _sector_pieces(plan, live):
    experiment = plan.experiment
    grid = experiment.powder_grid
    beam = plan.beam.k_in
    basis = np.stack(transverse_frame(beam, grid.zero))
    rectangles = ([np.empty((0, 3))] if experiment.aperture is None else
                  [panel_support_planes(rectangle) for rectangle in experiment.aperture.rectangles()])
    wedges = []
    for start, stop in zip(grid.azimuth[:-1], grid.azimuth[1:], strict=True):
        if stop-start >= 2*np.pi:
            wedges.append([np.empty((0, 3))])
            continue
        edges = [start, stop] if stop-start <= np.pi else [start, (start+stop)/2, stop]
        axes = np.stack([np.cos(edges), np.sin(edges)], axis=-1) @ basis
        inward = np.cross(beam, axes)
        wedges.append([np.stack([lower, -upper]) for lower, upper in zip(inward[:-1], inward[1:], strict=True)])
    for scan, k in enumerate(2*np.pi/wavelength_A(plan.energies)):
        x = .5*np.minimum(grid.radial/k, 2.)**2
        pieces = []
        for i, j in zip(*np.nonzero(live[scan]), strict=True):
            for wedge in wedges[j]:
                for rectangle in rectangles:
                    normals = np.concatenate(([beam, -beam], wedge, rectangle))
                    levels = np.zeros(len(normals))
                    levels[:2] = 1-x[i+1], x[i]-1
                    pieces.append(((i, j), normals, levels, None))
        yield pieces


def run_powder(plan):
    """Run a prepared powder projection, keeping analyzer powers separate."""
    started = perf_counter()
    backend = plan.backend
    xp = backend.xp
    config = plan.powder_geometry
    experiment = plan.experiment
    grid = experiment.powder_grid
    real, complex_type = (xp.float64, xp.complex128) if plan.options["precision"] == "double" else (xp.float32, xp.complex64)
    explicit = grid.rays is not None
    coverage = plan.texture.coverage
    fields = config.fields
    density = plan.beam.coherencies
    n_fields = len(density) if fields is None else len(fields)
    dims = ("scan", "ray") if explicit else ("scan", "q_bin", "azimuth_bin")
    ray_live = np.ones(config.q_lab_Ainv.shape[:2], dtype=bool) if explicit else config.weights.reshape(
        config.q_lab_Ainv.shape[:2],
    ) > 0
    ray_live &= coverage > 0
    live = ray_live if explicit else (config.accepted_omega > 0) & (coverage > 0)
    variables = {}
    refinement = None
    coords = {"scan": np.arange(len(plan.energies)), "energy_eV": ("scan", plan.energies, {"units": "eV"}),
              "incident": np.arange(n_fields), "analyzer": ["s", "p"], "xyz": list("xyz"),
              "analyzer_transmission": ("analyzer", experiment.analyzer_weights),
              "texture_coverage": ((), coverage)}
    with backend.context():
        variables["valid"] = (dims, xp.asarray(live), {})
        incoming = None if fields is None else xp.asarray(fields, dtype=complex_type)
        coherency = None if density is None else xp.asarray(density, dtype=complex_type)
        sample = xp.asarray(experiment.specimen_rotation, dtype=real)
        rotations = sample @ xp.asarray(plan.texture.rotations, dtype=real)
        available = np.flatnonzero(plan.texture.valid & (plan.texture.weights > 0))
        lines = plan.reflections is not None
        adaptive = lines and not explicit and not grid.fixed_quadrature
        channels = xp.zeros((*ray_live.shape, 2, n_fields), dtype=real)
        if lines:
            coords.update(line_coordinates(plan))
            line_shape = ray_live.shape if explicit else config.accepted_omega.shape
            signed = xp.zeros((len(plan.reflections.hkl), *line_shape, 2, n_fields), dtype=real)
        if adaptive:
            refinement = dict(relative_tolerance=experiment.lines.panel_rtol or 1e-7,
                              max_order=experiment.lines.panel_max_order)
            for scan, (radial, azimuth), row, value in integrate_signed_apertures(
                    plan, _sector_pieces(plan, live), incoming, coherency, sample, rotations, available, refinement):
                signed[row, scan, radial, azimuth] += value
        elif lines and not explicit:
            refinement = dict(method="polar_gauss", status="unchecked", radial_order=grid.radial_order,
                              azimuth_order=grid.azimuth_order)
        for scan, mask in enumerate(ray_live if not adaptive else ()):
            ids = np.flatnonzero(mask)
            if not len(ids):
                continue
            q = xp.asarray(config.q_lab_Ainv[scan, ids], dtype=real)
            analyzer = config.outgoing[ids] if explicit else config.outgoing[scan, ids]
            analyzer = xp.asarray(analyzer, dtype=real)
            if lines:
                ray_weight = None if explicit else config.weights[scan].ravel()
                by_bin = signed[:, scan].reshape(len(plan.reflections.hkl), np.prod(line_shape[1:]), 2, n_fields)
                order = 1 if explicit else config.weights.shape[-1]
                bytes_per_ray = max(1, len(plan.reflections.hkl)) * 2 * n_fields * q.dtype.itemsize
                block = max(1, min(16384, plan.options["workspace_bytes"] // bytes_per_ray))
                for first in range(0, len(ids), block):
                    selection = slice(first, first + block)
                    indices = ids[selection]
                    powers = signed_line_power(
                        plan, q[selection], scan, analyzer[selection], incoming, coherency, sample, rotations, available,
                    )
                    channels[scan, xp.asarray(indices)] = powers.sum(axis=0)
                    if explicit:
                        by_bin[:, indices] = powers
                    else:
                        bins = indices // order
                        weighted = powers * xp.asarray(ray_weight[indices], dtype=real)[None, :, None, None]
                        starts = np.r_[0, np.flatnonzero(np.diff(bins)) + 1]
                        by_bin[:, bins[starts]] += xp.add.reduceat(weighted, xp.asarray(starts), axis=1)
            else:
                channels[scan, xp.asarray(ids)] = grain_power(
                    plan, q, scan, analyzer, incoming, coherency, sample, rotations, available,
                )
        support = xp.asarray(live)[..., None, None]
        if explicit:
            coords["k_out_unit"] = (("ray", "xyz"), config.rays)
            coords["q_lab_xyz"] = (dims + ("xyz",), config.q_lab_Ainv, {"units": "A^-1"})
            variables["analyzer_basis_xyz"] = (("ray", "analyzer", "xyz"), xp.asarray(config.outgoing, dtype=real),
                                                dict(config.analyzer_attrs))
            analyzed = xp.where(support, channels, xp.nan)
        else:
            omega = xp.asarray(config.accepted_omega, dtype=real)
            weights = xp.asarray(config.weights, dtype=real)
            power = channels.reshape((*weights.shape, 2, n_fields))
            total = signed.sum(axis=0) if adaptive else xp.sum(power*weights[..., None, None], axis=-3)
            integral = xp.where(support, total, xp.nan)
            analyzed = integral / xp.where(omega > 0, omega, 1.)[..., None, None]
            total_integral = xp.einsum("...ab,a->...b", integral, xp.asarray(experiment.analyzer_weights, dtype=real))
            variables.update(
                solid_angle_sr=(dims, omega, {"units": "sr"}),
                requested_solid_angle_sr=(dims, xp.asarray(config.requested_omega), {"units": "sr"}),
                geometric_coverage=(dims, xp.asarray(config.accepted_omega/config.requested_omega), {}),
                I_analyzed_integral=(dims + ("analyzer", "incident"), integral, {"units": "electron^2 sr"}),
                I_integral=(dims + ("incident",), total_integral, {"units": "electron^2 sr"}),
            )
            coords["q_edges_Ainv"] = ("q_edge", grid.radial, {"units": "A^-1"})
            coords["azimuth_edges_rad"] = ("azimuth_edge", grid.azimuth, {"units": "rad"})
            coords["azimuth_zero"] = ("xyz", config.azimuth_zero)
        raw = xp.einsum("...ab,a->...b", analyzed, xp.asarray(experiment.analyzer_weights, dtype=real))
        if lines:
            units = "electron^2" if explicit else "electron^2 sr"
            name = "I_line_analyzed" if explicit else "I_line_analyzed_integral"
            variables[name] = (
                ("reflection",) + dims + ("analyzer", "incident"),
                xp.where(support[None, ...], signed, xp.nan), {"units": units},
            )
        variables["I_analyzed"] = (dims + ("analyzer", "incident"), analyzed, {"units": "electron^2"})
        variables["I_raw"] = (dims + ("incident",), raw, {"units": "electron^2"})
        if experiment.normalize_at_eV is not None:
            matches = np.flatnonzero(plan.energies == experiment.normalize_at_eV)
            if len(matches) != 1:
                raise ValueError("normalize_at_eV must occur exactly once within Energies")
            reference = raw[matches[0]]
            ratio = xp.where(reference > 0, raw / xp.where(reference > 0, reference, 1.), xp.nan)
            variables["I_norm"] = (dims + ("incident",), ratio, {"units": "1", "reference_eV": experiment.normalize_at_eV})
        if fields is not None:
            coords["incident_jones_xyz"] = (("incident", "xyz"), fields)
        else:
            coords.update(cartesian_out=list("xyz"), cartesian_in=list("xyz"))
            variables["incident_coherency_xyz"] = (
                ("incident", "cartesian_out", "cartesian_in"), coherency, {"frame": "laboratory"},
            )
        backend.synchronize()
    metadata = json.loads(plan.metadata_json)
    if refinement is not None:
        metadata["powder_refinement"] = refinement
    metadata.update(powder_measure="differential ray" if explicit else "outgoing solid angle",
                    population_convention="absolute texture probability per coherent domain",
                    powder_orders=[grid.radial_order, grid.azimuth_order],
                    analyzer_basis=dict(config.analyzer_attrs), friedel="all finite-object phases")
    if lines:
        metadata["isolated_lines"] = line_metadata(plan)
        metadata["friedel"] = "explicit signed line weights"
    metadata["timings_s"]["solve"] = perf_counter() - started
    return DiffractionResult(variables, coords, json.dumps(metadata, sort_keys=True), backend)


def powder_debye(q_magnitude_Ainv, positions_A, factors, *, occupancy=None, u_iso_A2=None):
    """Return scalar SO(3)-averaged finite-object intensity in electron².

    Accept one scattering factor per site or a table (q, site). Each factor
    uses the reduced complex convention. Optional scalar U uses Å² and the
    supplied q magnitudes use angular Å⁻¹. Polarization and instrumental
    weighting are separate from this reference.
    """
    q = np.atleast_1d(real_array(q_magnitude_Ainv, "q_magnitude_Ainv"))
    positions = real_array(positions_A, "positions_A")
    if q.ndim != 1 or not len(q) or np.any(q < 0):
        raise ValueError("q_magnitude_Ainv must contain nonnegative magnitudes")
    if positions.ndim != 2 or positions.shape[1] != 3 or not len(positions):
        raise ValueError("positions_A must have shape (site, 3)")
    values = np.asarray(factors)
    if values.shape not in ((len(positions),), (len(q), len(positions))) or values.dtype.kind not in "fiuc" or not np.all(np.isfinite(values)):
        raise ValueError("factors must contain finite complex values with shape (site,) or (q, site)")
    occ = np.ones(len(positions)) if occupancy is None else real_array(occupancy, "occupancy")
    u = np.zeros(len(positions)) if u_iso_A2 is None else real_array(u_iso_A2, "u_iso_A2")
    if occ.shape != (len(positions),) or np.any((occ < 0) | (occ > 1)):
        raise ValueError("occupancy must give one population from 0 to 1 per site")
    if u.shape != (len(positions),) or np.any(u < 0):
        raise ValueError("u_iso_A2 must give a nonnegative displacement per site")
    weighted = values * occ * np.exp(-0.5 * q[:, None]**2 * u)
    distance = np.linalg.norm(positions[:, None] - positions, axis=-1)
    intensity = np.empty(len(q))
    for i, magnitude in enumerate(q):
        row = weighted[i]
        sinc = np.sinc(distance * (magnitude / np.pi))
        intensity[i] = np.vdot(row, sinc @ row).real
    return intensity
