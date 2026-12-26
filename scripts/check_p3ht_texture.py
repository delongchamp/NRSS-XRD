"""Audit polarized P3HT powders and pose populations against direct laboratory tensors."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from NRSS_XRD import Beam, DetectorPanel, Diffraction, Experiment, Material, OpticalConstants, Texture
from NRSS_XRD.conventions import wavelength_A
from check_p3ht_dwba import fixture, site_response
from check_panel_scaling import setup
from check_p3ht_textured import shaped, spin_grid


def direct(crystal, response, q, analyzer, fields, texture):
    result = np.zeros((len(q), 2, len(fields)))
    for first in range(0, len(texture.weights), 256):
        pose = texture.rotations[first:first+256]
        local_q = np.einsum("ri,pij->prj", q, pose)
        phase = np.exp(-1j*(local_q @ crystal.positions_A.T))
        local = np.einsum("prs,sij->prij", phase, response*crystal.occupancy[:, None, None])
        lab = pose[:, None] @ local @ pose[:, None].swapaxes(-1, -2)
        jones = np.einsum("rai,prij,ej->prae", analyzer, lab, fields)
        result += np.einsum("p,prae->rae", texture.weights[first:first+256], abs(jones)**2)
    return result


def verify(packet, backend):
    energy, crystal, optical, _, _, _, _, _ = fixture(packet)
    _, _, _, region, _ = setup(packet, 172)
    q_order = 2*np.pi*np.linalg.norm(np.linalg.inv(crystal.cell_A)[0])
    response = site_response(crystal, energy, optical, q_order)
    materials = {key: Material(key, site, OpticalConstants.constant(tensor))
                 for key, (site, tensor) in enumerate(zip(crystal.site_ids, response, strict=True), 1)}
    assignments = dict(zip(crystal.site_ids, materials, strict=True))
    base = Beam.grazing(1.6, "s")
    beam = Beam(base.k_in, fields=[base.polarization, np.cross(base.k_in, base.polarization)])
    k = 2*np.pi/wavelength_A(energy)
    elevation = 2*np.arcsin(q_order/(2*k))-np.deg2rad(1.6)
    center = np.array([145., 0., 145.*np.tan(elevation)])
    panel = DetectorPanel((3, 5), center, [.172, .172], u_hat=[0., 1., 0.], v_hat=[0., 0., 1.])
    source = panel.geometry(beam, [energy])
    rays = source.k_out_unit.values[1, [0, 1, 2, 4]]
    q = k*(rays-beam.k_in)
    spin, weights = spin_grid(65, .263, shaped)
    rotations = Rotation.from_rotvec(spin[:, None]*[0., 0., 1.]).as_matrix()
    active = rotations @ region.rotation
    tilt = Rotation.from_euler("x", 76., degrees=True).as_matrix()
    textures = {
        "uniform": Texture(active), "biased": Texture(active, weights=weights),
        "face_edge": Texture.mixture([Texture(active, weights=weights), Texture(active @ tilt)], [.76, .24]),
        "haar": Texture.powder_3d(10, 21, 23),
    }
    result = {}
    spectra = {}
    for label, texture in textures.items():
        experiment = Experiment.powder_rays(rays, analyzer_basis=[0., 1., .25], f0_mode="as_tabulated",
                                           apply_displacements=False)
        model = Diffraction(crystal, materials, assignments, {"Energies": [energy, energy, energy]},
                            beam=beam, texture=texture, experiment=experiment, backend=backend)
        observed = model.run()
        analyzer = observed.analyzer_basis_xyz.values
        expected = direct(crystal, response, q, analyzer, beam.fields([0.]), texture)
        value = observed.I_analyzed.values[0]
        np.testing.assert_allclose(value, expected, rtol=1e-10, atol=1e-8)
        np.testing.assert_array_equal(observed.I_analyzed[0], observed.I_analyzed[2])
        residual = value-expected
        where = np.unravel_index(abs(residual).argmax(), residual.shape)
        result[label] = dict(poses=len(texture.weights), signed_e2=float(residual[where]),
                             peak_scaled=float(abs(residual[where])/expected.max()),
                             q_lab_Ainv=q[where[0]].tolist(), analyzer_incident=list(map(int, where[1:])),
                             summed_channel_e2=value.sum(axis=0).tolist())
        spectra[label] = value
        if label == "haar":
            control = direct(crystal, response, q, analyzer, beam.fields([0.]), Texture.powder_3d(16, 33, 35))
            finer = direct(crystal, response, q, analyzer, beam.fields([0.]), Texture.powder_3d(20, 41, 43))
            peak = finer.max(axis=0)
            result[label]["fine_scaled"] = float((abs(control-finer)/peak).max())
            result[label]["observed_vs_fine_scaled"] = float((abs(value-finer)/peak).max())
            assert result[label]["fine_scaled"] < 1e-7 and result[label]["observed_vs_fine_scaled"] < 1e-6
    change = max(abs(spectra["uniform"]-spectra["biased"]).flat)/spectra["uniform"].max()
    assert change > 1e-3
    model.texture = textures["biased"]
    model.experiment = Experiment.fixed_panel(panel, analyzer_basis=[0., 1., .25], f0_mode="as_tabulated",
                                              apply_displacements=False)
    scanned = model.run()
    np.testing.assert_allclose(scanned.I_analyzed.values[0, 1, [0, 1, 2, 4]], spectra["biased"], rtol=1e-12)
    center_q = scanned.q_lab_xyz.values
    corner_q = scanned.q_lab_corners_xyz.values
    residuals = [np.max(abs(np.linalg.norm(values/k + beam.k_in, axis=-1)-1.)) for values in (center_q, corner_q)]
    assert max(residuals) < 1e-14
    return dict(backend=backend, energy_eV=energy, q_reference_Ainv=q_order, pole_cases=result,
                biased_change_scaled=float(change), center_and_corner_ewald_residual=list(map(float, residuals)),
                field_order=["s", "p"], response_off_diagonal_max=float(abs(response[:, 0, 1]).max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=("numpy", "cupy"), default="numpy")
    args = parser.parse_args()
    with args.output.open("x") as stream:
        json.dump(verify(args.packet, args.backend), stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
