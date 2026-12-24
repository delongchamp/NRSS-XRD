"""Explicit finite-object Born projection onto a fixed physical panel."""

from dataclasses import dataclass
import json
from time import perf_counter
from types import MappingProxyType

import numpy as np

from .conventions import frozen
from .domains import shape_amplitude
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


def prepare_panel(experiment, beam, energies, angles):
    """Resolve unchanged pixel positions and polarization bases for each live ray."""
    geometry = experiment.panel.geometry(beam, energies, roi=experiment.roi)
    rays = geometry.k_out_unit.values
    outgoing, attrs = outgoing_analyzers(beam.k_in, rays, experiment.analyzer_basis, default="scattering_plane")
    fields = beam.fields(angles)
    coords = MappingProxyType({
        name: (value.dims, frozen(value.values), dict(value.attrs))
        for name, value in geometry.coords.items()
    })
    return PanelPreparation(
        coords, frozen(geometry.illuminated.values), frozen(geometry.detector_active.values), frozen(geometry.roi.values),
        frozen(geometry.solid_angle_sr.values), frozen(outgoing), MappingProxyType(attrs),
        None if fields is None else frozen(fields),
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
    with backend.context():
        analyzer = xp.asarray(config.outgoing.reshape(-1, 2, 3), dtype=real)
        solid_angle = xp.asarray(config.solid_angle, dtype=real)
        fields_native = None if fields is None else xp.asarray(fields, dtype=complex_dtype)
        density = None if coherencies is None else xp.asarray(coherencies, dtype=complex_dtype)
        measured = xp.full((len(plan.energies), np.prod(panel_shape), 2, n_incident), xp.nan, dtype=real)
        sample = xp.asarray(experiment.specimen_rotation, dtype=real)
        rotation = sample @ xp.asarray(plan.texture.rotations, dtype=real)
        available = np.flatnonzero(plan.texture.valid & (plan.texture.weights > 0))
        for scan, computed in enumerate(support):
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
    metadata["timings_s"]["solve"] = perf_counter() - started
    return DiffractionResult(variables, coords, json.dumps(metadata, sort_keys=True), backend)
