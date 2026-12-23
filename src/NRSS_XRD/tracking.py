"""Elastic Bragg motion and fixed laboratory polarization projection."""

import numpy as np

from .conventions import cartesian_A, wavelength_A
from .polarization import analyzer_vectors, jones_channels, transverse_frame


def prepare_tracking(crystal, q_xyz, energies, experiment, beam, texture, angles_deg):
    """Solve one Ewald-closed laboratory pose per scan and signed reflection."""
    plane = experiment.plane_direction
    if plane is None:
        plane = (1, 0, 0) if abs(beam.k_in[0]) < 1 - 1e-12 else (0, 1, 0)
    tangent, s = transverse_frame(beam.k_in, plane)
    magnitude = np.linalg.norm(q_xyz, axis=1)
    q_crystal = q_xyz / magnitude[:, None]
    source_pole = q_crystal @ texture.rotation.T
    source_datum = texture.rotation @ cartesian_A(crystal.cell_A, experiment.roll_zero_uvw)
    source_sigma = source_datum - (source_pole @ source_datum)[:, None] * source_pole
    sigma_norm = np.linalg.norm(source_sigma, axis=1)
    if np.any(sigma_norm <= 1e-12 * np.linalg.norm(source_datum)):
        bad = experiment.hkl[sigma_norm <= 1e-12 * np.linalg.norm(source_datum)].tolist()
        raise ValueError(f"roll_zero_uvw is parallel to reflection pole(s) {bad}")
    source_sigma /= sigma_norm[:, None]
    source = np.stack([source_pole, np.cross(source_sigma, source_pole), source_sigma], axis=-1)
    scale = 2 * np.pi / wavelength_A(energies)
    sine = magnitude[None, :] / (2 * scale[:, None])
    live = sine <= np.nextafter(1., np.inf)
    theta = np.arcsin(np.clip(sine, 0, 1))
    cos, sin = np.cos(theta)[..., None], np.sin(theta)[..., None]
    target_pole = cos * tangent - sin * beam.k_in
    target_sigma = np.broadcast_to(s, target_pole.shape)
    target = np.stack([target_pole, np.cross(target_sigma, target_pole), target_sigma], axis=-1)
    specimen_pose = target @ source.swapaxes(-1, -2)
    pose = specimen_pose @ texture.rotation
    k_out = np.cos(2 * theta)[..., None] * beam.k_in + np.sin(2 * theta)[..., None] * tangent
    q_lab = scale[:, None, None] * (k_out - beam.k_in)
    outgoing = analyzer_vectors(k_out, s)
    incoming = analyzer_vectors(beam.k_in, s)
    fields = beam.fields(angles_deg)
    return {
        "live": live,
        "theta": theta,
        "pose": pose,
        "specimen_pose": specimen_pose,
        "q_lab": q_lab,
        "k_out": k_out,
        "outgoing": outgoing,
        "incoming": incoming,
        "fields": fields,
        "coherencies": beam.coherencies,
        "plane": tangent,
    }


def project_tracked(
    backend, amplitude, geometry, energies, experiment, angles_deg, *, specimen=None, laboratory=None,
):
    """Return tracked Jones and intensity variables and laboratory coordinates."""
    xp = backend.xp
    precision = amplitude.real.dtype
    pose = xp.asarray(geometry["pose"], dtype=precision)
    lab = pose @ amplitude @ pose.swapaxes(-1, -2)
    if specimen is not None:
        sample = xp.asarray(geometry["specimen_pose"], dtype=precision)
        lab += sample @ specimen @ sample.swapaxes(-1, -2)
    if laboratory is not None:
        lab += laboratory
    outgoing = xp.asarray(geometry["outgoing"], dtype=precision)
    canonical = xp.asarray(geometry["incoming"], dtype=precision)
    base = jones_channels(xp, lab, canonical, outgoing)
    live = xp.asarray(geometry["live"])
    pairs = ("scan", "reflection")
    variables = {
        "J_sp": (pairs + ("analyzer", "incoming_basis"), xp.where(live[..., None, None], base, xp.nan), {"units": "electron"}),
        "valid": (pairs, live, {}),
        "support": (pairs, live, {}),
    }
    coordinates = {
        "analyzer": ["s", "p"],
        "incoming_basis": ["s", "p"],
        "analyzer_transmission": ("analyzer", experiment.analyzer_weights),
        "k_out_unit": (pairs + ("xyz",), np.where(geometry["live"][..., None], geometry["k_out"], np.nan)),
        "q_lab_xyz": (
            pairs + ("xyz",), np.where(geometry["live"][..., None], geometry["q_lab"], np.nan),
            {"units": "A^-1", "frame": "laboratory"},
        ),
        "bragg_angle_deg": (pairs, np.where(geometry["live"], np.rad2deg(geometry["theta"]), np.nan), {"units": "degree"}),
        "sample_rotation": (
            pairs + ("cartesian_out", "cartesian_in"),
            np.where(geometry["live"][..., None, None], geometry["pose"], np.nan),
        ),
        "specimen_rotation": (
            pairs + ("cartesian_out", "cartesian_in"),
            np.where(geometry["live"][..., None, None], geometry["specimen_pose"], np.nan),
        ),
        "scattering_plane_direction": ("xyz", geometry["plane"]),
    }
    dims = pairs + ("analyzer", "incident")
    if geometry["fields"] is not None:
        incident = geometry["fields"]
        jones = jones_channels(xp, lab, xp.asarray(incident, dtype=amplitude.dtype), outgoing)
        variables["J"] = (dims, xp.where(live[..., None, None], jones, xp.nan), {"units": "electron"})
        intensity = xp.abs(jones) ** 2
        coordinates["incident_jones_xyz"] = (("incident", "xyz"), incident)
        if len(angles_deg) == len(incident):
            coordinates["incident_angle_deg"] = ("incident", angles_deg, {"units": "degree"})
        count = len(incident)
    else:
        density = xp.asarray(geometry["coherencies"], dtype=amplitude.dtype)
        cartesian_jones = outgoing @ lab
        intensity = xp.einsum("...ai,bij,...aj->...ab", cartesian_jones, density, cartesian_jones.conj()).real
        intensity = xp.maximum(intensity, 0)
        count = len(density)
    weights = xp.asarray(experiment.analyzer_weights, dtype=precision)
    total = xp.einsum("...ab,a->...b", intensity, weights)
    variables["I_analyzed"] = (
        dims, xp.where(live[..., None, None], intensity, xp.nan), {"units": "electron^2"},
    )
    variables["I_raw"] = (pairs + ("incident",), xp.where(live[..., None], total, xp.nan), {"units": "electron^2"})
    coordinates["incident"] = np.arange(count)
    if experiment.normalize_at_eV is not None:
        matches = np.flatnonzero(energies == experiment.normalize_at_eV)
        if len(matches) != 1:
            raise ValueError("normalize_at_eV must occur exactly once within Energies")
        index = matches[0]
        denominator = total[index]
        supported = live[index, :, None] & (denominator > 0)
        quotient = total / xp.where(supported, denominator, 1)
        variables["I_norm"] = (
            pairs + ("incident",), xp.where(live[..., None] & supported, quotient, xp.nan),
            {"units": "1", "reference_eV": experiment.normalize_at_eV},
        )
    return variables, coordinates
