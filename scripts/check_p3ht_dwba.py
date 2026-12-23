"""Compare finite Dudenko (100) scattering with matched Born, absorption and DWBA rays."""

import argparse
from itertools import product
from pathlib import Path

import gemmi
import numpy as np
from scipy.spatial.transform import Rotation

from NRSS_XRD import (
    Beam, Crystal, DetectorPanel, FiniteDomain, Layer, LayerStack, LayeredScattering, ScatteringRegion, atomic_f0,
)
from NRSS_XRD.conventions import wavelength_A
from check_layer_fields import data, layer


def motif(crystal, energy, optical, order):
    rotation = Rotation.from_rotvec(np.deg2rad(30) * np.array([0., 0., 1.])).as_matrix()
    sulfur = np.array([optical[f"fp_{axis}"] - 1j * optical[f"fpp_{axis}"] for axis in "xyz"])
    q100 = 2 * np.pi * np.linalg.norm(np.linalg.inv(crystal.cell_A)[0])
    factors = {}
    for element in ("H", "C", "S"):
        elastic = atomic_f0(element, q100)
        if element == "S":
            factors[element] = rotation @ np.diag(sulfur + elastic) @ rotation.T
        else:
            anomalous = 0j if element == "H" else complex(*gemmi.cromer_liberman(6, energy)).conjugate()
            factors[element] = (elastic + anomalous) * np.eye(3)
    sites = np.stack([factors[element] for element in crystal.elements]) * crystal.occupancy[:, None, None]
    g, w = np.polynomial.legendre.leggauss(order)
    layout = np.array(list(product(range(order), repeat=3)))
    weights = (w[layout] / 2).prod(axis=1)
    background = -weights[:, None, None] * sites.sum(axis=0)
    positions = np.vstack([crystal.positions_A, ((1 + g[layout]) / 2) @ crystal.cell_A.T])
    contrast = np.concatenate([sites, background])
    np.testing.assert_allclose(contrast.sum(axis=0), 0, atol=2e-12)
    return Crystal(positions - crystal.cell_A.sum(axis=1) / 2), contrast, q100


def population(q100, energy, grain, contrast, domain, rolls, *, depths=(240., 500., 760.)):
    # Set the sample's preferred normal once using the nominal 1.6° geometry.
    angle = np.deg2rad(1.6)
    target_exit = 2 * np.arcsin(q100 * wavelength_A(energy) / (4 * np.pi)) - angle
    normal = np.array([np.cos(target_exit) - np.cos(angle), 0., np.sin(target_exit) + np.sin(angle)])
    normal /= np.linalg.norm(normal)
    center = np.arctan2(normal[0], normal[2]) - np.pi / 2
    poses = []
    for tilt, depth, roll in product((-2.5, 2.5), depths, np.arange(rolls) * 2 * np.pi / rolls):
        fixed = Rotation.from_rotvec([0, center + np.deg2rad(tilt), 0])
        around_normal = Rotation.from_rotvec([roll, 0, 0])
        rotation = (fixed * around_normal).as_matrix()
        poses.append((depth, ScatteringRegion.from_crystal("P3HT", grain, contrast, origin_A=[0, 0, -depth],
                                                          rotation=rotation, domain=domain)))
    return poses


def intensities(energy, beam, rays, poses, vacuum, stack, beta, backend, *, ray_block=25):
    out = np.full((3, len(rays)), np.nan)
    valid = np.flatnonzero(rays[:, 2] > 0)
    fields = beam.fields([0.])
    a_i = -beam.k_in[2]
    mu_per_beta = 4 * np.pi / wavelength_A(energy)
    for start in range(0, len(valid), ray_block):
        selected = valid[start:start+ray_block]
        live_rays = rays[selected]
        born = LayeredScattering(vacuum, energy, beam.k_in, live_rays, backend=backend)
        distorted = LayeredScattering(stack, energy, beam.k_in, live_rays, backend=backend)
        a_f = live_rays[:, 2]
        p_in = beta[0] + (beta[1] - beta[0]) * (1 - a_i**2)
        p_out = beta[0] + (beta[1] - beta[0]) * (1 - a_f**2)
        inverse_path = mu_per_beta * (p_in / a_i + np.column_stack([np.full(len(a_f), beta[0]), p_out]) / a_f[:, None])
        sums = np.zeros((3, len(selected)))
        with born.backend.context():
            xp = born.backend.xp
            layers = distorted.population([region for _, region in poses], fields=fields)
            sums[2] = born.backend.to_host(layers[..., 0].sum(axis=1))
            intensity = xp.zeros((2, len(selected)))
            loss = xp.asarray(inverse_path)
            for depth, region in poses:
                analyzed = born.intensity(born.jones(region), fields=fields)[..., 0]
                intensity[0] += analyzed.sum(axis=-1)
                intensity[1] += (analyzed * xp.exp(-depth * loss)).sum(axis=-1)
            sums[:2] = born.backend.to_host(intensity) / len(poses)
        out[:, selected] = sums
    return out


def draw(path, panel_geometry, maps, traces, elevation):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    names = ("Born", "Straight-path absorption", "Layered fields")
    corners = panel_geometry.q_lab_corners_xyz.values[0]
    maximum = np.nanmax(maps[1])
    for column, name in enumerate(names):
        ax = axes[0, column]
        im = ax.pcolormesh(corners[..., 1], corners[..., 2], maps[1, column], vmin=0, vmax=maximum, shading="flat")
        ax.set_aspect("equal")
        ax.set_title(name)
        ax.set_xlabel(r"$q_y$ (Å$^{-1}$)")
        ax.set_ylabel(r"$q_z$ (Å$^{-1}$)")
        ax = axes[1, column]
        for incidence, trace in zip((0.8, 1.6), traces, strict=True):
            ax.plot(elevation, trace[column], label=f"{incidence:g}° incidence")
        ax.set_xlabel("Exit elevation (degrees)")
        ax.set_ylabel("Intensity (electron² per domain)")
        ax.legend(frameon=False)
    fig.colorbar(im, ax=axes[0], label="Intensity (electron² per domain)")
    fig.savefig(path, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=("numpy", "cupy"), default="numpy")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    args.output.mkdir()
    energy = 2477.6
    cif = args.packet / "reference/mcneill/P3HT_Dudenko.cif"
    crystal = Crystal.from_cif(cif, x_hkl=[1, 0, 0], z_uvw=[0, 0, 1])
    sulfur = data(args.packet / "reference/gi/S_anomalous.csv")
    optical = sulfur[np.argmin(abs(sulfur["energy_eV"] - energy))]
    assert abs(optical["energy_eV"] - energy) < 1e-10
    grain, contrast, q100 = motif(crystal, energy, optical, 4)
    domain = FiniteDomain((4, 1, 1), crystal.cell_A, origin_A=-1.5 * crystal.cell_A[:, 0])
    table = data(args.packet / "reference/layer/optics.csv")
    v = table[np.argmin(abs(table["E_eV"] - energy))]
    plane = v["delta_plane"] + 1j * v["beta_plane"]
    normal = v["delta_normal"] + 1j * v["beta_normal"]
    stack = LayerStack(Layer("air"), [layer("P3HT", np.diag([plane, plane, normal]), thickness_nm=100)],
                       layer("Si", v["delta_Si"] + 1j * v["beta_Si"]))
    vacuum = LayerStack(Layer("air"), [Layer("P3HT", thickness_nm=100)], Layer("Si"))
    panel = DetectorPanel((15, 19), (145., 0., 42.), (5., 7.), u_hat=(0, 1, 0), v_hat=(0, 0, 1))
    elevation = np.linspace(0.2, 24, 121)
    alpha = np.deg2rad(elevation)
    exit_rays = np.column_stack([np.cos(alpha), np.zeros(len(alpha)), np.sin(alpha)])
    poses, fine, finer = [population(q100, energy, grain, contrast, domain, rolls) for rolls in (4, 8, 16)]
    grain_refined, contrast_refined, _ = motif(crystal, energy, optical, 6)
    background_refined = population(q100, energy, grain_refined, contrast_refined, domain, 4)
    maps, traces, panels = [], [], []
    for incidence in (0.8, 1.6):
        beam = Beam.grazing(incidence, "p")
        panel_geometry = panel.geometry(beam, [energy])
        panel_rays = panel_geometry.k_out_unit.values.reshape(-1, 3)
        mats = (vacuum, stack, (plane.imag, normal.imag), args.backend)
        full = intensities(energy, beam, panel_rays, poses, *mats)
        full[:, ~panel_geometry.valid.values.reshape(-1)] = np.nan
        trace = intensities(energy, beam, exit_rays, poses, *mats)
        trial = intensities(energy, beam, exit_rays, fine, *mats)
        reference = intensities(energy, beam, exit_rays, finer, *mats)
        numerical = [np.max(abs(value - reference), axis=1) / np.max(reference, axis=1) for value in (trace, trial)]
        assert np.max(numerical[1]) < 1e-6
        print(f"{incidence:g}° incidence, {len(poses)} grain centers and poses, {np.isnan(full[2]).sum()} masked panel rays")
        print(f"relative to 16 rolls, max difference / peak with 4 and 8 rolls {numerical[0]} {numerical[1]}")
        lamellar = (elevation >= 12) & (elevation <= 20)
        lamellar_peaks = elevation[lamellar][np.argmax(reference[:, lamellar], axis=1)]
        print(f"(100) window peak elevations {lamellar_peaks}, peak intensities {np.max(reference[:, lamellar], axis=1)}")
        sampled = np.flatnonzero(lamellar)[::4]
        checked_background = intensities(energy, beam, exit_rays[sampled], background_refined, *mats)
        residual = np.max(abs(checked_background - trace[:, sampled]), axis=1) / np.max(trace[:, sampled], axis=1)
        assert np.max(residual) < 0.01
        print(f"background quadrature order 4 vs 6, sampled (100) max difference / peak {residual}")
        np.testing.assert_array_equal(np.isnan(full[0]), np.isnan(full[2]))
        two_theta = np.rad2deg(np.arccos(np.clip(panel_rays @ beam.k_in, -1, 1))).max()
        assert 2 * np.rad2deg(np.arcsin(q100 * wavelength_A(energy) / (4 * np.pi))) < two_theta < 80
        print(f"maximum panel 2θ {two_theta:.3f}°, outside panel (020) and (002)")
        maps.append(full.reshape((3, *panel.shape)))
        traces.append(reference)
        panels.append(panel_geometry.q_lab_xyz.values[0])
    np.savez_compressed(args.output / "p3ht-dwba.npz", power=maps, traces=traces, q_lab_Ainv=panels,
                        alpha_f_deg=elevation, alpha_i_deg=[0.8, 1.6], branches=["born", "absorption", "dwba"])
    if args.plot:
        draw(args.output / "p3ht-dwba.png", panel_geometry, np.asarray(maps), traces, elevation)


if __name__ == "__main__":
    main()
