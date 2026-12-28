"""Compare finite Dudenko (100) scattering with matched Born, absorption and DWBA rays."""

import argparse
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import gemmi
import numpy as np
from scipy.spatial.transform import Rotation

from NRSS_XRD import (
    Beam, Crystal, DetectorPanel, FiniteDomain, Layer, LayerStack, LayeredScattering, ScatteringRegion, UniformCell, atomic_f0,
)
from NRSS_XRD.conventions import wavelength_A
from check_layer_fields import data, layer


def site_response(crystal, energy, optical, elastic_q):
    rotation = Rotation.from_rotvec(np.deg2rad(30) * np.array([0., 0., 1.])).as_matrix()
    sulfur = np.array([optical[f"fp_{axis}"] - 1j * optical[f"fpp_{axis}"] for axis in "xyz"])
    factors = {}
    for element in ("H", "C", "S"):
        elastic = atomic_f0(element, elastic_q)
        if element == "S":
            factors[element] = rotation @ np.diag(sulfur + elastic) @ rotation.T
        else:
            anomalous = 0j if element == "H" else complex(*gemmi.cromer_liberman(6, energy)).conjugate()
            factors[element] = (elastic + anomalous) * np.eye(3)
    return np.stack([factors[element] for element in crystal.elements])


def motif(crystal, energy, optical, order=None):
    """Prepare physical site factors or an explicitly selected quadrature control."""
    q100 = 2 * np.pi * np.linalg.norm(np.linalg.inv(crystal.cell_A)[0])
    center = crystal.cell_A.sum(axis=1) / 2
    sites = site_response(crystal, energy, optical, q100)
    if order is None:
        grain = Crystal(crystal.positions_A - center, site_ids=crystal.site_ids, elements=crystal.elements,
                        occupancy=crystal.occupancy, cell=crystal.cell_A)
        return grain, sites, q100
    sites *= crystal.occupancy[:, None, None]
    g, w = np.polynomial.legendre.leggauss(order)
    layout = np.array(list(product(range(order), repeat=3)))
    weights = (w[layout] / 2).prod(axis=1)
    background = -weights[:, None, None] * sites.sum(axis=0)
    positions = np.vstack([crystal.positions_A, ((1 + g[layout]) / 2) @ crystal.cell_A.T])
    contrast = np.concatenate([sites, background])
    np.testing.assert_allclose(contrast.sum(axis=0), 0, atol=2e-12)
    return Crystal(positions - center), contrast, q100


def motif_cell(grain):
    """Select exact compensation for the physical motif returned above."""
    return None if grain.cell_A is None else UniformCell(grain.cell_A, center_A=(0., 0., 0.))


def population(q100, energy, grain, contrast, domain, rolls, *, depths=(240., 500., 760.), roll_origin_deg=0.):
    # Set the sample's preferred normal once using the nominal 1.6° geometry.
    angle = np.deg2rad(1.6)
    target_exit = 2 * np.arcsin(q100 * wavelength_A(energy) / (4 * np.pi)) - angle
    normal = np.array([np.cos(target_exit) - np.cos(angle), 0., np.sin(target_exit) + np.sin(angle)])
    normal /= np.linalg.norm(normal)
    center = np.arctan2(normal[0], normal[2]) - np.pi / 2
    poses = []
    azimuths = np.deg2rad(roll_origin_deg) + np.arange(rolls) * 2 * np.pi / rolls
    for tilt, depth, roll in product((-2.5, 2.5), depths, azimuths):
        fixed = Rotation.from_rotvec([0, center + np.deg2rad(tilt), 0])
        around_normal = Rotation.from_rotvec([roll, 0, 0])
        rotation = (fixed * around_normal).as_matrix()
        poses.append((depth, ScatteringRegion.from_crystal("P3HT", grain, contrast, origin_A=[0, 0, -depth],
                                                          rotation=rotation, domain=domain, uniform_cell=motif_cell(grain))))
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


def fixture(packet):
    energy = 2477.6
    cif = packet / "reference/mcneill/P3HT_Dudenko.cif"
    crystal = Crystal.from_cif(cif, x_hkl=[1, 0, 0], z_uvw=[0, 0, 1])
    sulfur = data(packet / "reference/gi/S_anomalous.csv")
    optical = sulfur[np.argmin(abs(sulfur["energy_eV"] - energy))]
    assert abs(optical["energy_eV"] - energy) < 1e-10
    domain = FiniteDomain((4, 1, 1), crystal.cell_A, origin_A=-1.5 * crystal.cell_A[:, 0])
    stack, vacuum, beta = layer_optics(packet, energy)
    panel = DetectorPanel((15, 19), (145., 0., 42.), (5., 7.), u_hat=(0, 1, 0), v_hat=(0, 0, 1))
    return energy, crystal, optical, domain, vacuum, stack, beta, panel


def layer_optics(packet, energy):
    table = data(packet / "reference/layer/optics.csv")
    v = table[np.argmin(abs(table["E_eV"] - energy))]
    if abs(v["E_eV"] - energy) > 1e-10:
        raise ValueError(f"the fixture requires tabulated layer optics at {energy:g} eV")
    plane = v["delta_plane"] + 1j * v["beta_plane"]
    normal = v["delta_normal"] + 1j * v["beta_normal"]
    stack = LayerStack(Layer("air"), [layer("P3HT", np.diag([plane, plane, normal]), thickness_nm=100)],
                       layer("Si", v["delta_Si"] + 1j * v["beta_Si"]))
    vacuum = LayerStack(Layer("air"), [Layer("P3HT", thickness_nm=100)], Layer("Si"))
    return stack, vacuum, (plane.imag, normal.imag)


def convergence(path, observed, expected):
    """Compare all three raw branches and weight each physical pixel once."""
    for key in ("alpha_i_deg", "branches", "q_lab_Ainv", "solid_angle_sr"):
        np.testing.assert_array_equal(observed[key], expected[key])
    np.testing.assert_array_equal(np.isfinite(observed["power"]), np.isfinite(expected["power"]))
    metrics = []
    for index, incidence in enumerate(observed["alpha_i_deg"]):
        weak = ((8, 0), (14, 9)) if index == 0 else ((7, 0), (14, 9))
        solid = observed["solid_angle_sr"][index]
        lamellar = (observed["exit_angle_deg"][index] >= 12) & (observed["exit_angle_deg"][index] <= 20)
        for label, test, ref in zip(observed["branches"], observed["power"][index], expected["power"][index], strict=True):
            difference = test - ref
            live = np.isfinite(ref)
            worst = list(np.unravel_index(np.nanargmax(abs(difference)), ref.shape))
            row = {
                "incidence_deg": float(incidence), "branch": str(label), "peak_e2": float(np.nanmax(ref)),
                "worst_pixel_vu": [int(i) for i in worst],
                "max_abs_error_e2": float(np.nanmax(abs(difference))),
                "weak_pixels": [{"v": v, "u": u, "test_e2": float(test[v, u]), "reference_e2": float(ref[v, u]),
                                 "signed_error_e2": float(difference[v, u])} for v, u in weak],
                "roi": {},
            }
            for name, accepted in (("full", live), ("100_exit_12_to_20_deg", live & lamellar)):
                row["roi"][name] = {
                    "live_pixels": int(accepted.sum()),
                    "max_error_over_peak": float(max(abs(difference[accepted])) / max(ref[accepted])),
                    "integral_e2_sr": float(solid[accepted] @ test[accepted]),
                    "reference_e2_sr": float(solid[accepted] @ ref[accepted]),
                    "relative_integral_error": float((solid[accepted] @ difference[accepted]) / (solid[accepted] @ ref[accepted])),
                }
            metrics.append(row)
    path.write_text(json.dumps(metrics, indent=2) + "\n")
    return max(abs(region[key]) for row in metrics for region in row["roi"].values()
               for key in ("max_error_over_peak", "relative_integral_error"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=("numpy", "cupy"), default="numpy")
    parser.add_argument("--rolls", type=int, default=16)
    parser.add_argument("--background-order", type=int, help="explicit discrete cell quadrature per axis")
    parser.add_argument("--roll-origin-deg", type=float, default=0.)
    parser.add_argument("--ray-block", type=int, default=64)
    parser.add_argument("--panel-only", action="store_true")
    parser.add_argument("--reference", type=Path, help="refined three-branch p3ht-dwba.npz")
    parser.add_argument("--expect-underresolved", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if (min(args.rolls, args.ray_block) < 1 or args.background_order is not None and args.background_order < 1
            or not np.isfinite(args.roll_origin_deg)):
        parser.error("node counts and ray block must be positive, and roll origin must be finite")
    if args.expect_underresolved and args.reference is None:
        parser.error("--expect-underresolved requires --reference")
    args.output.mkdir()
    energy, crystal, optical, domain, vacuum, stack, beta, panel = fixture(args.packet)
    grain, contrast, q100 = motif(crystal, energy, optical, args.background_order)
    poses = population(q100, energy, grain, contrast, domain, args.rolls, roll_origin_deg=args.roll_origin_deg)
    elevation = np.linspace(0.2, 24, 121)
    alpha = np.deg2rad(elevation)
    exit_rays = np.column_stack([np.cos(alpha), np.zeros(len(alpha)), np.sin(alpha)])
    arrays = {key: [] for key in ("power", "traces", "q_lab_Ainv", "q_lab_corners_Ainv", "solid_angle_sr", "exit_angle_deg")}
    timings = []
    for incidence in (0.8, 1.6):
        beam = Beam.grazing(incidence, "p")
        panel_geometry = panel.geometry(beam, [energy])
        panel_rays = panel_geometry.k_out_unit.values.reshape(-1, 3)
        mats = (vacuum, stack, beta, args.backend)
        start = perf_counter()
        full = intensities(energy, beam, panel_rays, poses, *mats, ray_block=args.ray_block)
        timings.append(perf_counter() - start)
        full[:, ~panel_geometry.valid.values.reshape(-1)] = np.nan
        print(f"{incidence:g}° incidence, {len(poses)} poses, {np.isnan(full[2]).sum()} masked rays, {timings[-1]:.3f} s", flush=True)
        np.testing.assert_array_equal(np.isnan(full[0]), np.isnan(full[2]))
        two_theta = np.rad2deg(np.arccos(np.clip(panel_rays @ beam.k_in, -1, 1))).max()
        assert 2 * np.rad2deg(np.arcsin(q100 * wavelength_A(energy) / (4 * np.pi))) < two_theta < 80
        print(f"maximum panel 2θ {two_theta:.3f}°, outside panel (020) and (002)")
        arrays["power"].append(full.reshape((3, *panel.shape)))
        arrays["q_lab_Ainv"].append(panel_geometry.q_lab_xyz.values[0])
        arrays["q_lab_corners_Ainv"].append(panel_geometry.q_lab_corners_xyz.values[0])
        arrays["solid_angle_sr"].append(panel_geometry.solid_angle_sr.values)
        arrays["exit_angle_deg"].append(panel_geometry.exit_angle_deg.values)
        if not args.panel_only or args.plot:
            arrays["traces"].append(intensities(energy, beam, exit_rays, poses, *mats, ray_block=args.ray_block))
    arrays = {key: np.asarray(value) for key, value in arrays.items()}
    arrays.update(alpha_f_deg=elevation, alpha_i_deg=np.array([0.8, 1.6]), branches=np.array(["born", "absorption", "dwba"]))
    np.savez_compressed(args.output / "p3ht-dwba.npz", **arrays)
    (args.output / "sampling.json").write_text(json.dumps({
        "rolls": args.rolls, "roll_origin_deg": args.roll_origin_deg, "cell_background_order_per_axis": args.background_order,
        "cell_background": "analytical" if args.background_order is None else "discrete quadrature",
        "discrete_grain_depths_nm": [24, 50, 76], "discrete_tilt_offsets_deg": [-2.5, 2.5],
        "domain_repeats": [4, 1, 1], "film_thickness_nm": 100, "energy_eV": energy, "beta_plane_normal": beta,
        "backend": args.backend, "ray_block": args.ray_block, "panel_solve_s": timings,
    }, indent=2) + "\n")
    if args.reference is not None:
        with np.load(args.reference) as refined:
            worst = convergence(args.output / "convergence.json", arrays, refined)
        print(f"Worst peak-scaled pixel or relative integral discrepancy {worst:.8g}", flush=True)
        if (worst >= 1e-6) != args.expect_underresolved:
            raise AssertionError("unexpected full-panel convergence result")
    if args.plot:
        draw(args.output / "p3ht-dwba.png", panel_geometry, arrays["power"], arrays["traces"], elevation)


if __name__ == "__main__":
    main()
