"""Explicit finite-object Born projection onto a fixed physical panel."""

from dataclasses import dataclass
import json
from time import perf_counter
from types import MappingProxyType

import numpy as np

from .conventions import frozen
from .domains import shape_amplitude
from .polarization import analyzer_vectors, transverse_frame
from .results import DiffractionResult
from .solvers import direct_amplitudes
from .tracking import project_fields


@dataclass(frozen=True, slots=True)
class PanelPreparation:
    """Read-only lab ray and analyzer arrays captured during preparation."""

    coords: object
    valid: np.ndarray
    roi: np.ndarray
    solid_angle: np.ndarray
    outgoing: np.ndarray
    fields: np.ndarray | None


def prepare_panel(experiment, beam, energies, angles):
    """Resolve unchanged pixel positions and polarization bases for each live ray."""
    geometry = experiment.panel.geometry(beam, energies, roi=experiment.roi)
    rays = geometry.k_out_unit.values
    s = np.cross(beam.k_in, rays)
    norms = np.linalg.norm(s, axis=-1, keepdims=True)
    collinear = norms < 1e-12
    reference = np.eye(3)[np.argmin(abs(beam.k_in))]
    _, fallback = transverse_frame(beam.k_in, reference)
    sigma = np.where(collinear, fallback, s / np.where(collinear, 1, norms))
    outgoing = analyzer_vectors(rays, sigma)
    fields = beam.fields(angles)
    coords = MappingProxyType({
        name: (value.dims, frozen(value.values), dict(value.attrs))
        for name, value in geometry.coords.items()
    })
    return PanelPreparation(
        coords, frozen(geometry.valid.values), frozen(geometry.roi.values),
        frozen(geometry.solid_angle_sr.values), frozen(outgoing),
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
    live_mask = config.valid & (coverage > 0)
    with backend.context():
        analyzer = xp.asarray(config.outgoing.reshape(-1, 2, 3), dtype=real)
        solid_angle = xp.asarray(config.solid_angle, dtype=real)
        fields_native = None if fields is None else xp.asarray(fields, dtype=complex_dtype)
        density = None if coherencies is None else xp.asarray(coherencies, dtype=complex_dtype)
        measured = xp.full((len(plan.energies), np.prod(panel_shape), 2, n_incident), xp.nan, dtype=real)
        sample = xp.asarray(experiment.specimen_rotation, dtype=real)
        rotation = sample @ xp.asarray(plan.texture.rotations, dtype=real)
        available = np.flatnonzero(plan.texture.valid & (plan.texture.weights > 0))
        for scan, live in enumerate(live_mask):
            pixel = np.flatnonzero(live)
            if not len(pixel):
                continue
            indices = xp.asarray(pixel)
            q_lab = xp.asarray(plan.q_xyz[scan].reshape(-1, 3)[pixel], dtype=real)
            outgoing = analyzer[indices]
            intensity = xp.zeros((len(pixel), 2, n_incident), dtype=real)
            for pose in available:
                lab = _panel_scatter(plan, q_lab, scan, rotation[pose], sample)
                _, grain = project_fields(xp, lab, outgoing, fields_native, density)
                intensity += plan.texture.weights[pose] * grain
            measured[scan, indices] = intensity
        measured = measured.reshape((len(plan.energies), *panel_shape, 2, n_incident))
        transmission = xp.asarray(experiment.analyzer_weights, dtype=real)
        total = xp.einsum("...ab,a->...b", measured, transmission)
        variables = {
            "valid": (dims, xp.asarray(live_mask), {}),
            "support": (dims, xp.asarray(live_mask), {}),
            "roi": (("v", "u"), xp.asarray(config.roi), {}),
            "solid_angle_sr": (("v", "u"), solid_angle, {"units": "sr"}),
            "I_analyzed": (dims + ("analyzer", "incident"), measured, {"units": "electron^2"}),
            "I_raw": (dims + ("incident",), total, {"units": "electron^2"}),
            "I_pixel_solid_angle": (dims + ("incident",), total * solid_angle[..., None], {"units": "electron^2 sr"}),
        }
        if experiment.normalize_at_eV is not None:
            matches = np.flatnonzero(plan.energies == experiment.normalize_at_eV)
            if len(matches) != 1:
                raise ValueError("normalize_at_eV must occur exactly once within Energies")
            denominator = total[matches[0]]
            valid = denominator > 0
            normalized = xp.where(valid, total / xp.where(valid, denominator, 1), xp.nan)
            variables["I_norm"] = (dims + ("incident",), normalized, {"units": "1", "reference_eV": experiment.normalize_at_eV})
        backend.synchronize()
    coords = {
        **config.coords,
        "analyzer": ["s", "p"], "analyzer_transmission": ("analyzer", experiment.analyzer_weights),
        "incident": np.arange(n_incident), "texture_coverage": ((), coverage),
    }
    if fields is not None:
        coords["incident_jones_xyz"] = (("incident", "xyz"), fields)
    metadata = json.loads(plan.metadata_json)
    metadata["timings_s"]["solve"] = perf_counter() - started
    return DiffractionResult(variables, coords, json.dumps(metadata, sort_keys=True), backend)
