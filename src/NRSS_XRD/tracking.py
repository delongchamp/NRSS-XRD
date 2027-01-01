"""Elastic Bragg motion and fixed laboratory polarization projection."""

import numpy as np

from .conventions import cartesian_A, rotation, wavelength_A
from .polarization import analyzer_vectors, jones_channels, outgoing_analyzers, transverse_frame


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
        bad = experiment.signed_hkl[sigma_norm <= 1e-12 * np.linalg.norm(source_datum)].tolist()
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
    outgoing, analyzer_attrs = outgoing_analyzers(
        beam.k_in, k_out, experiment.analyzer_basis, default="scattering_plane", scattering_s=s,
    )
    incoming = analyzer_vectors(beam.k_in, s)
    fields = beam.fields(angles_deg)
    azimuth = np.deg2rad(np.remainder(experiment.roll_angles_deg, 360))
    orders = np.arange(1, 5)
    moments = experiment.roll_weights @ np.exp(1j * azimuth[:, None] * orders)
    nodes = np.arange(9) * 40.
    kernel = (1 + 2 * (np.exp(-1j * np.deg2rad(nodes)[:, None] * orders) @ moments).real) / len(nodes)
    return {
        "live": live,
        "theta": theta,
        "pose": pose,
        "roll_basis": target,
        "specimen_pose": specimen_pose,
        "q_lab": q_lab,
        "k_out": k_out,
        "outgoing": outgoing,
        "analyzer_attrs": analyzer_attrs,
        "incoming": incoming,
        "fields": fields,
        "coherencies": beam.coherencies,
        "plane": tangent,
        "roll_moments": moments,
        "harmonic_angles_deg": nodes,
        "harmonic_kernel": kernel,
    }


def project_fields(xp, lab, outgoing, fields, coherencies):
    """Project pure or mixed incident fields into outgoing transverse intensities."""
    if fields is not None:
        jones = jones_channels(xp, lab, fields, outgoing)
        return jones, xp.abs(jones) ** 2
    cartesian_jones = outgoing @ lab
    intensity = xp.einsum("...ai,bij,...aj->...ab", cartesian_jones, coherencies, cartesian_jones.conj()).real
    return None, xp.maximum(intensity, 0)


def _roll_average(xp, amplitude, pose, basis, fixed, outgoing, fields, density, angles, weights, *, signed=False):
    lab = intensity = None
    for roll_deg, weight in zip(angles, weights, strict=True):
        if weight == 0:
            continue
        grain_pose = pose
        if roll_deg % 360:
            roll = xp.asarray(rotation((1, 0, 0), roll_deg), dtype=pose.dtype)
            grain_pose = (basis @ roll @ basis.swapaxes(-1, -2)) @ pose
        oriented = grain_pose @ amplitude @ grain_pose.swapaxes(-1, -2)
        if fixed is not None:
            oriented += fixed
        if signed:
            if fields is not None:
                channels = jones_channels(xp, oriented, fields, outgoing)
                grain_intensity = channels * channels.conj()
            else:
                channels = outgoing @ oriented
                grain_intensity = xp.einsum("...ai,bij,...aj->...ab", channels, density, channels.conj())
        else:
            _, grain_intensity = project_fields(xp, oriented, outgoing, fields, density)
        lab = weight * oriented if lab is None else lab + weight * oriented
        intensity = weight * grain_intensity if intensity is None else intensity + weight * grain_intensity
    return lab, intensity


def project_tracked(
    backend, amplitude, geometry, experiment, angles_deg, *, specimen=None, laboratory=None, roll_method=None,
    admit_explicit=None,
):
    """Return tracked Jones and intensity variables and laboratory coordinates."""
    xp = backend.xp
    precision = amplitude.real.dtype
    pose = xp.asarray(geometry["pose"], dtype=precision)
    target = xp.asarray(geometry["roll_basis"], dtype=precision)
    fixed = None
    if specimen is not None:
        sample = xp.asarray(geometry["specimen_pose"], dtype=precision)
        fixed = sample @ specimen @ sample.swapaxes(-1, -2)
    if laboratory is not None:
        fixed = laboratory if fixed is None else fixed + laboratory
    outgoing = xp.asarray(geometry["outgoing"], dtype=precision)
    canonical = xp.asarray(geometry["incoming"], dtype=precision)
    incident = geometry["fields"]
    fields = None if incident is None else xp.asarray(incident, dtype=amplitude.dtype)
    density = None if fields is not None else xp.asarray(geometry["coherencies"], dtype=amplitude.dtype)
    averaged = len(experiment.roll_angles_deg) > 1
    args = (xp, amplitude, pose, target, fixed, outgoing, fields, density)
    use_harmonic = (experiment.roll_method if roll_method is None else roll_method) == "harmonic" and np.count_nonzero(experiment.roll_weights) > 9
    leakage = xp.zeros((), dtype=precision)
    if use_harmonic:
        lab, raw = _roll_average(*args, geometry["harmonic_angles_deg"], geometry["harmonic_kernel"], signed=True)
        intensity = raw.real
        peak = xp.max(abs(intensity))
        leakage = xp.max(abs(raw.imag)) / xp.where(peak > 0., peak, 1.)
        # The signed quadrature can lose a weak signal to floating-point cancellation.
        use_harmonic = not bool(xp.any((intensity < 0) | ~xp.isfinite(raw)) | (leakage > 1e-11))
        if not use_harmonic:
            del lab, raw, intensity
            if admit_explicit is not None:
                admit_explicit()
    if not use_harmonic:
        lab, intensity = _roll_average(*args, experiment.roll_angles_deg, experiment.roll_weights)
    base = jones_channels(xp, lab, canonical, outgoing)
    live = xp.asarray(geometry["live"])
    pairs = ("scan", "reflection")
    basis_name = "J_sp_mean" if averaged else "J_sp"
    variables = {
        basis_name: (pairs + ("analyzer", "incoming_basis"), xp.where(live[..., None, None], base, xp.nan), {"units": "electron"}),
        "valid": (pairs, live, {}),
        "support": (pairs, live, {}),
        "roll_prereal_imaginary_peak": ((), leakage, {"units": "1", "scale": "peak analyzed power"}),
        "analyzer_basis_xyz": (
            pairs + ("analyzer", "xyz"), xp.where(live[..., None, None], outgoing, xp.nan), dict(geometry["analyzer_attrs"]),
        ),
        "incoming_basis_xyz": (("incoming_basis", "xyz"), canonical, {"second_axis": "s cross k_in"}),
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
        "roll_angle_deg": ("roll", experiment.roll_angles_deg, {"units": "degree"}),
        "roll_probability": ("roll", experiment.roll_weights),
        "roll_method_used": ((), "harmonic" if use_harmonic else "explicit"),
        "roll_harmonic": np.arange(1, 5),
        "roll_moment_real": ("roll_harmonic", geometry["roll_moments"].real),
        "roll_moment_imag": ("roll_harmonic", geometry["roll_moments"].imag),
    }
    if not averaged and experiment.roll_angles_deg[0] % 360:
        target_cpu = geometry["roll_basis"]
        single = target_cpu @ rotation((1, 0, 0), experiment.roll_angles_deg[0]) @ target_cpu.swapaxes(-1, -2) @ geometry["pose"]
        coordinates["sample_rotation"] = (
            pairs + ("cartesian_out", "cartesian_in"), np.where(geometry["live"][..., None, None], single, np.nan),
        )
    dims = pairs + ("analyzer", "incident")
    mean_jones, intensity_from_mean = project_fields(xp, lab, outgoing, fields, density)
    if fields is not None:
        name = "J_mean" if averaged else "J"
        variables[name] = (dims, xp.where(live[..., None, None], mean_jones, xp.nan), {"units": "electron"})
        coordinates["incident_jones_xyz"] = (("incident", "xyz"), incident)
        if len(angles_deg) == len(incident):
            coordinates["incident_angle_deg"] = ("incident", angles_deg, {"units": "degree"})
    else:
        variables["incident_coherency_xyz"] = (("incident", "cartesian_out", "cartesian_in"), density, {"frame": "laboratory"})
    weights = xp.asarray(experiment.analyzer_weights, dtype=precision)
    total = xp.einsum("...ab,a->...b", intensity, weights)
    variables["I_analyzed"] = (
        dims, xp.where(live[..., None, None], intensity, xp.nan), {"units": "electron^2"},
    )
    variables["I_raw"] = (pairs + ("incident",), xp.where(live[..., None], total, xp.nan), {"units": "electron^2"})
    coordinates["incident"] = np.arange(intensity.shape[-1])
    if averaged:
        mean_power = xp.einsum("...ab,a->...b", intensity_from_mean, weights)
        variables["I_from_mean_f"] = (
            pairs + ("incident",), xp.where(live[..., None], mean_power, xp.nan), {"units": "electron^2"},
        )
    return variables, coordinates


def _split_sign(spec, *, shared=False):
    """Unpack the adjacent signed solves without copying device data."""
    dims, values, *attrs = spec
    if dims[:2] != ("scan", "reflection"):
        return spec
    if shared:
        return (dims, values[:, ::2], *attrs)
    shape = (values.shape[0], values.shape[1] // 2, 2, *values.shape[2:])
    return (dims[:2] + ("friedel_sign",) + dims[2:], values.reshape(shape), *attrs)


def finish_tracking(xp, variables, coordinates, energies, experiment):
    """Mix independent grain powers on the active backend, then normalize."""
    w = experiment.friedel_weight
    if w is not None:
        # Both poses have identical elastic accessibility and lab rays.
        # Keep the signed Jones channels, amplitudes and crystal poses intact.
        shared = {"valid", "support", "analyzer_basis_xyz"}
        for name, spec in variables.items():
            variables[name] = _split_sign(spec, shared=name in shared)
        for name, spec in coordinates.items():
            if isinstance(spec, tuple) and isinstance(spec[0], tuple):
                coordinates[name] = _split_sign(spec, shared=name in {"bragg_angle_deg", "k_out_unit", "q_lab_xyz"})
        coordinates["friedel_sign"] = [1, -1]
        coordinates["friedel_probability"] = ("friedel_sign", [w, 1 - w])
        for name in ("I_raw", "I_analyzed", "I_from_mean_f"):
            if name not in variables:
                continue
            variables["I_signed" if name == "I_raw" else name + "_signed"] = variables[name]
            dims, values, attrs = variables[name]
            if w == 1 or w == 0:
                mixed = values[:, :, 0 if w == 1 else 1]
            else:
                mixed = w * values[:, :, 0] + (1 - w) * values[:, :, 1]
            variables[name] = (dims[:2] + dims[3:], mixed, dict(attrs, friedel_weight=w))
    if experiment.normalize_at_eV is not None:
        matches = np.flatnonzero(energies == experiment.normalize_at_eV)
        if len(matches) != 1:
            raise ValueError("normalize_at_eV must occur exactly once within Energies")
        index = matches[0]
        dims, total, _ = variables["I_raw"]
        live = variables["valid"][1]
        denominator = total[index]
        supported = live[index, :, None] & (denominator > 0)
        quotient = total / xp.where(supported, denominator, 1)
        variables["I_norm"] = (
            dims, xp.where(live[..., None] & supported, quotient, xp.nan),
            {"units": "1", "reference_eV": experiment.normalize_at_eV},
        )
