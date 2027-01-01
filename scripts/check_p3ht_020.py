"""Test a separate wide-angle, finite-domain (020) P3HT collection geometry."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from NRSS_XRD import (Beam, DetectorPanel, Diffraction, Experiment, FiniteDomain, Material, OpticalConstants,
                      Texture, reduce_panel, straight_path_absorption)
from NRSS_XRD.conventions import reciprocal_vectors, wavelength_A
from check_p3ht_dwba import data, fixture, layer_optics, site_response


def wide_panel(radius, size, ray, phi, elevation, *, masked=False):
    u = [-np.sin(phi), np.cos(phi), 0.]
    v = [-np.sin(elevation) * np.cos(phi), -np.sin(elevation) * np.sin(phi), np.cos(elevation)]
    pitch = 2 * radius * np.tan(np.deg2rad(20)) / size
    mask = np.zeros((size, size), bool)
    if masked:
        mask[size // 2 - 1:size // 2 + 2, size // 2 + 1] = True
    return DetectorPanel((size, size), radius * ray, [pitch, pitch], u_hat=u, v_hat=v, mask=mask)


def solve(crystal, materials, assignment, energies, beam, panel, domain, texture):
    model = Diffraction(
        crystal, materials, assignment, {"Energies": energies}, beam=beam, texture=texture,
        experiment=Experiment.fixed_panel(panel, domain=domain, f0_mode="as_tabulated"),
    )
    return model.run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    nominal, crystal, _, _, _, _, _, _ = fixture(args.packet)
    vectors = reciprocal_vectors(crystal.cell_A, [[0, 2, 0], [0, 0, 2]])
    q020, q002 = np.linalg.norm(vectors, axis=-1)
    incidence = 1.6
    beam = Beam.grazing(incidence, "p")
    elev = np.deg2rad(24.)
    theta2 = 2 * np.arcsin(q020 * wavelength_A(nominal) / (4 * np.pi))
    phi = np.arccos((np.cos(theta2) - beam.k_in[2] * np.sin(elev)) / (beam.k_in[0] * np.cos(elev)))
    ray = np.array([np.cos(elev)*np.cos(phi), np.cos(elev)*np.sin(phi), np.sin(elev)])
    target = 2 * np.pi / wavelength_A(nominal) * (ray - beam.k_in)
    rotation = Rotation.align_vectors(target[None], vectors[:1])[0].as_matrix()
    np.testing.assert_allclose(rotation @ vectors[0], target, atol=1e-14)
    assert np.linalg.norm(rotation @ vectors[1] - target) > 1.
    texture = Texture.spin([0., 0., 1.], [-2.5, 0., 2.5], base_rotation=rotation)
    repeats = np.array([6, 3, 4])
    domain = FiniteDomain(repeats, crystal.cell_A, origin_A=-0.5 * (crystal.cell_A @ (repeats - 1)))
    energies = np.array([2475., nominal, 2484.])
    sulfur = data(args.packet / "reference/gi/S_anomalous.csv")
    responses = []
    betas = []
    for energy in energies:
        row = sulfur[np.argmin(abs(sulfur["energy_eV"] - energy))]
        assert abs(energy - row["energy_eV"]) < 1e-10
        responses.append(site_response(crystal, energy, row, q020))
        betas.append(layer_optics(args.packet, energy)[2])
    materials = {}
    assignment = {}
    for index, element in enumerate(crystal.elements):
        if element not in assignment:
            key = len(materials) + 1
            materials[key] = Material(key, element, OpticalConstants(energies, np.asarray(responses)[:, index]))
            assignment[element] = key
    assignment = {site: assignment[el] for site, el in zip(crystal.site_ids, crystal.elements, strict=True)}
    checks, maps = [], {}
    for size, masked in ((61, False), (121, False), (121, True)):
        panel = wide_panel(160., size, ray, phi, elev, masked=masked)
        raw = solve(crystal, materials, assignment, energies, beam, panel, domain, texture)
        assert np.all(raw.exit_angle_deg > 0)
        delta = raw.q_lab_xyz.values @ rotation - vectors[0]
        radius = np.linalg.norm(delta, axis=-1)
        roi = radius[1] <= .28
        attenuation = raw.I_raw.isel(incident=0, drop=True).copy()
        beta = np.asarray(betas)[:, :1, None]
        mu = 40 * np.pi / wavelength_A(energies)[:, None, None] * beta
        attenuation.values = straight_path_absorption(100., mu, mu, incidence, raw.exit_angle_deg.values)
        reduction = reduce_panel(raw, roi=roi)
        absorbed = reduce_panel(raw, roi=roi, attenuation=attenuation)
        full = reduce_panel(raw)
        entry = {
            "samples_per_axis": size, "inactive_pixels": int((~raw.detector_active).sum()),
            "roi_pixels": int(roi.sum()), "roi_geometric_coverage": reduction.roi_solid_angle_coverage.values.tolist(),
            "roi_area_e2_sr": reduction.I_roi_signal.values[:, 0].tolist(),
            "full_acceptance_area_e2_sr": full.I_roi_signal.values[:, 0].tolist(),
            "roi_absorbed_e2_sr": absorbed.I_roi_signal.values[:, 0].tolist(),
            "roi_fraction_of_panel": (reduction.I_roi_signal.values / full.I_roi_signal.values).ravel().tolist(),
        }
        checks.append(entry)
        key = f"{size}_{int(masked)}"
        maps[f"power_{key}"] = raw.I_raw.values
        maps[f"q_{key}"] = raw.q_lab_xyz.values
        maps[f"roi_{key}"] = roi
    relative = abs(np.asarray(checks[0]["roi_area_e2_sr"]) / checks[1]["roi_area_e2_sr"] - 1)
    if np.max(relative) >= .015:
        raise AssertionError(f"wide-angle ROI quadrature did not converge: {relative}")
    assert np.all(np.asarray(checks[2]["roi_area_e2_sr"]) < checks[1]["roi_area_e2_sr"])
    report = {
        "model": "kinematic finite domains; optional isotropic attenuation uses film plane beta; reconstructed optics",
        "energy_eV": energies.tolist(), "signed_hkl": [0, 2, 0], "center_q_Ainv": q020, "competing_002_q_Ainv": q002,
        "two_theta_deg": np.rad2deg(theta2), "incidence_deg": incidence, "exit_elevation_deg": np.rad2deg(elev),
        "exit_azimuth_deg": np.rad2deg(phi), "repeats": repeats.tolist(), "roi_center_radius_Ainv": .28,
        "relative_area_change_under_pixel_refinement": relative.tolist(), "areas": checks,
    }
    (args.output / "p3ht-020.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(args.output / "p3ht-020.npz", **maps)


if __name__ == "__main__":
    main()
