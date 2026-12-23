"""Reconstruct the projected and tracked P3HT (100)/(200) benchmark."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from NRSS_XRD import Beam, Crystal, Diffraction, Experiment, Material, OpticalConstants, SiteMap, euler_zyz


def columns(path):
    return np.genfromtxt(path, names=True, delimiter=",")


def scalar_scan(crystal, energy, species):
    """Run a forward scalar replay of the published projection."""
    registry = {
        key: Material(key, el, OpticalConstants(energy, values))
        for key, (el, values) in enumerate(species.items(), 1)
    }
    by_element = {material.name: key for key, material in registry.items()}
    assignments = {
        site: by_element[el] for site, el in zip(crystal.site_ids, crystal.elements, strict=True)
    }
    simulation = Diffraction(
        crystal, registry, assignments, {"Energies": energy},
        experiment=Experiment.structure_factors(
            [1, 0, 0], f0_mode="as_tabulated", apply_displacements=False,
        ),
    )
    return simulation.run().F_scalar.values[:, 0]


def dans_projection(path):
    """Return a matched positive-phase Dans calculation for a fixed CIF and hkl."""
    import Dans_Diffraction as dans
    from Dans_Diffraction.functions_scattering import sf_xray_dispersion

    crystal = dans.Crystal(str(path))
    uvw, elements, _, occupancy, _, _ = crystal.Structure.get()
    q = crystal.Cell.calculateQ([[1, 0, 0]])
    positions = crystal.Cell.calculateR(uvw)

    def evaluate(species):
        factors = np.stack([species[element].conj() for element in elements], axis=0)
        return sf_xray_dispersion(q, positions, factors[None], occ=occupancy)[0].conj()

    return evaluate


def projected_controls(reference, optical, output, *, compare_dans):
    """Score both explicit x/y projections against visible Fig. 7 readings."""
    figure3 = columns(reference / "S_P3HT_Fig3_spincoated.csv")
    fig3_values = np.column_stack([figure3[key] for key in figure3.dtype.names]).T
    e3, f1, f2, c1, c2, h1, h2 = fig3_values
    reference3 = columns(reference / "replay_Fig3_e2.csv")
    reference67 = columns(reference / "replay_Fig6_Fig7_e2.csv")
    energy = optical["energy_eV"]
    f = {
        key: optical[f"{key}_f1_e"] - 1j * optical[f"{key}_f2_e"]
        for key in ("C", "H", "S_x", "S_y", "S_z")
    }
    base = {"C": f["C"], "H": f["H"]}
    result3 = {"energy_eV": e3}
    result67 = {"energy_eV": energy}
    dans_residuals = []
    worst = 0.0
    for name in ("Kayunkid", "Dudenko"):
        cif = reference / f"P3HT_{name}.cif"
        crystal = Crystal.from_cif(cif)
        scans = [(result3, name + "_e2", e3, {"C": c1 - 1j*c2, "H": h1 - 1j*h2, "S": 16+f1-1j*f2})]
        scans.append((result67, name + "_z_e2", energy, base | {"S": f["S_z"]}))
        for tilt in (0, 10, 20, 30, 40):
            cos2 = np.cos(np.deg2rad(tilt))**2
            first = cos2 * f["S_x"] + (1 - cos2) * f["S_y"]
            scans.append((result67, f"{name}_tilt{tilt}_e2", energy, base | {"S": first}))
            if name == "Kayunkid" and tilt in (0, 30, 40):
                swapped = cos2 * f["S_y"] + (1 - cos2) * f["S_x"]
                scans.append((result67, f"{name}_swapped{tilt}_e2", energy, base | {"S": swapped}))
        evaluate = dans_projection(cif) if compare_dans else None
        for table, label, schedule, species in scans:
            amplitude = scalar_scan(crystal, schedule, species)
            table[label] = abs(amplitude)**2
            if evaluate is not None:
                matched = evaluate(species)
                np.testing.assert_allclose(amplitude, matched, atol=5e-12, rtol=1e-12)
                dans_residuals.append((label, len(schedule), np.max(abs(amplitude - matched))))
    if dans_residuals:
        with (output / "projected-dans.csv").open("w") as handle:
            handle.write("projection,count,max_abs_residual_e\n")
            for label, count, residual in dans_residuals:
                handle.write(f"{label},{count},{residual:.12g}\n")
        print("Projected direct Dans comparison", sum(count for _, count, _ in dans_residuals),
              "amplitudes, max residual/e", max(residual for _, _, residual in dans_residuals))
    for name, actual, expected in (("fig3", result3, reference3), ("fig6-7", result67, reference67)):
        for key, values in actual.items():
            np.testing.assert_allclose(values, expected[key], atol=6e-9, rtol=1e-12)
            worst = max(worst, float(np.max(abs(values - expected[key]))))
        np.savetxt(output / f"{name}.csv", np.column_stack(list(actual.values())), delimiter=",",
                   header=",".join(actual), comments="")
    selected = columns(reference / "Fig7_calculated_spot_checks.csv")
    checks = []
    for tilt, key in zip((0, 30, 40), selected.dtype.names[1:], strict=True):
        live = np.isfinite(selected[key])
        x = selected["energy_eV"][live]
        main = np.interp(x, energy, result67[f"Kayunkid_tilt{tilt}_e2"])
        alternate = np.interp(x, energy, result67[f"Kayunkid_swapped{tilt}_e2"])
        checks.extend(zip(x, np.repeat(tilt, len(x)), selected[key][live], main, alternate, strict=True))
    checks = np.asarray(checks)
    assert len(checks) == 37
    error = 100 * abs(checks[:, 3:] / checks[:, 2, None] - 1)
    np.savetxt(output / "fig7-selected.csv", checks, delimiter=",",
               header="energy_eV,tilt_deg,figure_e2,x_first_e2,y_first_e2", comments="")
    print(f"Projected Figs. 3, 6 and 7 max intensity residual {worst:.6g} electron² against rounded tables")
    print("Fig. 7 visible samples", len(checks), "median % x-first/y-first", np.median(error, axis=0))


def tracked_controls(packet, sidecar, energy, output, *, backend):
    """Run both orders and test each tracked channel against a Cartesian projection."""
    simulation = Diffraction.from_files(
        sidecar, config={"Energies": energy, "EAngleRotation": [0, 90, 90]},
        experiment=Experiment.track_bragg(
            [[1, 0, 0], [2, 0, 0]], roll_zero_uvw=(0, 0, 1),
            f0_mode="as_tabulated", apply_displacements=False, normalize_at_eV=2470,
        ),
        beam=Beam(polarization=(1, 0, 0)), backend=backend,
    )
    frames = simulation.assignments.frames
    shell = columns(packet / "reference/tensor/comparison.csv")
    maximum_closure = maximum_projector = maximum_jones = 0.0
    published = None
    raw = []
    for tilt in (0, 10, 20, 30, 40):
        rotation = euler_zyz(tilt, 0, 0)
        simulation.assignments = SiteMap(
            simulation.assignments.by_site, frames={site: rotation for site in frames},
        )
        result = simulation.run()
        assert result.valid.values.all()
        q_model = np.einsum("erij,rj->eri", result.sample_rotation.values, result.q_xyz.values)
        maximum_closure = max(maximum_closure, float(np.max(abs(q_model - result.q_lab_xyz.values))))
        pose = result.sample_rotation.values
        lab = pose @ result.F_crystal.values @ pose.swapaxes(-1, -2)
        polarization = np.eye(3)[:, :2]
        radiated = lab @ polarization
        k_out = result.k_out_unit.values
        projection = radiated - k_out[..., None] * np.einsum("eri,erip->erp", k_out, radiated)[..., None, :]
        expected = np.sum(abs(projection)**2, axis=2)
        maximum_projector = max(maximum_projector, float(np.max(abs(expected - result.I_raw.values))))
        np.testing.assert_allclose(result.I_raw.values, expected, rtol=5e-13, atol=1e-10)
        normal = result.q_xyz.values / np.linalg.norm(result.q_xyz.values, axis=1, keepdims=True)
        c = simulation.crystal.cell_A[:, 2]
        sigma = c - (normal @ c)[:, None] * normal
        sigma /= np.linalg.norm(sigma, axis=1, keepdims=True)
        crystal_basis = np.stack([normal, np.cross(sigma, normal), sigma], axis=-1)
        local = crystal_basis.swapaxes(-1, -2) @ result.F_crystal.values @ crystal_basis
        theta = np.deg2rad(result.bragg_angle_deg.values)
        cos, sin = np.cos(theta), np.sin(theta)
        np.testing.assert_allclose(local[..., 2, :2], 0, atol=1e-10)
        jones = np.zeros_like(result.J.values)
        jones[..., 0, 1] = local[..., 2, 2]
        jones[..., 1, 0] = local[..., 0, 0] * cos**2 - local[..., 1, 1] * sin**2
        maximum_jones = max(maximum_jones, float(np.max(abs(jones - result.J.values))))
        np.testing.assert_allclose(result.J.values, jones, rtol=5e-13, atol=1e-10)
        projected = abs(np.diagonal(local, axis1=-2, axis2=-1)[..., [0, 2]])**2
        scalar_f = local.trace(axis1=-2, axis2=-1) / 3
        scalar = abs(scalar_f)[..., None]**2 * np.stack([np.cos(2 * theta)**2, np.ones_like(theta)], axis=-1)
        if tilt == 30:
            independent = np.stack([shell["pi_selected_e2"], shell["sigma_selected_e2"]], axis=-1)
            np.testing.assert_allclose(result.I_raw.values[:, 0], independent, rtol=2e-9, atol=1e-8)
            published = result
        for order in range(2):
            block = np.column_stack([
                energy, np.full(len(energy), tilt), np.full(len(energy), order + 1),
                result.bragg_angle_deg.values[:, order],
                result.I_raw.values[:, order], result.I_norm.values[:, order],
                projected[:, order], scalar[:, order],
            ])
            raw.append(block)
    print("Tracked P3HT", backend, "Ewald residual Å^-1", maximum_closure,
          "projector residual electron²", maximum_projector, "zero-roll Jones residual electron", maximum_jones)
    print("30° (100), 2477.5 eV [pi, sigma]",
          published.I_raw.values[np.flatnonzero(energy == 2477.5)[0], 0].tolist())
    np.savetxt(output / f"tracked-{backend}.csv", np.vstack(raw), delimiter=",", comments="", header=(
        "energy_eV,optical_tilt_deg,h,theta_deg,I_pi_e2,I_sigma_e2,I_pi_norm,I_sigma_norm,"
        "projected_pi_e2,projected_sigma_e2,orient_avg_f_pi_e2,orient_avg_f_sigma_e2"
    ))
    return published


def draw(dataset, target):
    """Render the two P3HT energy scans and both laboratory fields."""
    import matplotlib.pyplot as plt

    colors = ("xkcd:bright blue", "xkcd:frog green")
    with plt.style.context("dark_background"):
        fig, axes = plt.subplots(1, 2, figsize=(12.8, 7.2), sharex=True, sharey=True, layout="constrained")
        for i, ax in enumerate(axes):
            for j, (label, color) in enumerate(zip(("π incidence", "σ incidence"), colors, strict=True)):
                result = dataset.I_raw.isel(reflection=i, incident=j)
                ax.plot(dataset.energy_eV, result, label=label, color=color, lw=1.5)
            ax.set_title(f"P3HT ({int(dataset.h[i])}00)", fontsize=16)
            ax.set_xlabel("Photon energy (eV)", fontsize=14)
            ax.grid(alpha=0.15)
        axes[0].set_ylabel("Unanalysed intensity (electron²)", fontsize=14)
        axes[1].legend(frameon=False)
        fig.savefig(target, dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("sidecar", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=("numpy", "cupy"), default="numpy")
    parser.add_argument("--dans", action="store_true", help="check all projected amplitudes against Dans_Diffraction")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    args.output.mkdir()
    reference = args.packet / "reference/mcneill"
    table = reference / "P3HT_forward_factors.csv"
    optical = columns(table)
    print("Forward table SHA-256", hashlib.sha256(table.read_bytes()).hexdigest())
    if args.backend == "numpy":
        projected_controls(reference, optical, args.output, compare_dans=args.dans)
    published = tracked_controls(args.packet, args.sidecar, optical["energy_eV"], args.output, backend=args.backend)
    if args.plot:
        draw(published, args.output / "p3ht-30deg.png")


if __name__ == "__main__":
    main()
