"""Regenerate tutorials 17–20 from local source files. No downloads are performed."""

import argparse
import csv
from pathlib import Path

import gemmi
import numpy as np

from NRSS_XRD import Crystal, OpticalConstants
from NRSS_XRD._tutorial_workflows import chloride_scan, response, species_phases, structure_factors
from NRSS_XRD.optics import atomic_f0


def read(path):
    return np.loadtxt(path, delimiter=",", skiprows=1).T


def save(path, header, columns):
    np.savetxt(path, np.column_stack(columns), delimiter=",", header=header, comments="")


def lamellar_crystal(path):
    return Crystal.from_file(path, x_hkl=[1, 0, 0], z_uvw=[0, 0, 1])


def p3ht_factors(path):
    energy, *factors = read(path)
    sulfur = response(energy, np.asarray(factors[:6:2]).T, np.asarray(factors[1:6:2]).T)
    carbon = response(energy, *factors[6:8])
    hydrogen = response(energy, *factors[8:10])
    return energy, {"C": carbon, "H": hydrogen, "S": sulfur}


def chloride(root, out):
    from _tutorial_pgbttt import donor_sheet

    energy = np.linspace(2812, 2844, 321)
    workbook = root / "pgBTTT_GIRXRD/inputs/Cl-_f1_f2.xlsx"
    _, native_energy, f1, f2 = donor_sheet(workbook, "Cl-").T
    use = (native_energy >= 2811) & (native_energy <= 2845)
    chloride_donor = response(native_energy[use], f1[use], f2[use])
    # Use the proxy as an ionic forward total. The same ionic elastic table
    # therefore supplies both ends of the finite-q correction.
    old = gemmi.IT92_get_ignore_charge()
    try:
        gemmi.IT92_set_ignore_charge(False)
        ionic = gemmi.IT92_get_exact(gemmi.Element("Cl"), -1)
    finally:
        gemmi.IT92_set_ignore_charge(old)

    def ion(q):
        return chloride_donor.at(energy) + ionic.calculate_sf((q / (4 * np.pi))**2) - ionic.calculate_sf(0.)

    backgrounds = {}
    for element, atomic_number in (("C", 6), ("H", 1), ("S", 16)):
        values = [gemmi.cromer_liberman(atomic_number, e) for e in energy] if element != "H" else [(0, 0)] * len(energy)
        f1, f2 = np.asarray(values).T
        backgrounds[element] = f1 - 1j * f2

    def host(element, q):
        return atomic_f0(element, q) + backgrounds[element]

    crystal = lamellar_crystal(root / "P3HT_McNeill/P3HT_Dudenko.cif")
    dataset = chloride_scan(crystal, energy, host, ion)
    power = dataset.power
    mean = power.mean("sign")
    reference = mean.isel(scan=0)
    signed_pct = 100 * (power / reference - 1)
    np.testing.assert_allclose(signed_pct.mean("sign"), 100 * (mean / reference - 1), atol=3e-13)
    with (out / "scans17.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("model", "offset", "h", "scan", "energy_eV", "x_A", "ion_real", "ion_imag",
                         "I_plus", "I_minus", "I_mean", "I_ref", "pct_plus", "pct_minus", "pct_mean"))
        for model in dataset.model.values:
            for offset in dataset.offset.values:
                for h in dataset.h.values:
                    key = dict(model=model, offset=offset, h=h)
                    weight = dataset.ion_weight.sel(key).item()
                    x = dataset.x_A.sel(offset=offset).item()
                    for i, (e, values, change) in enumerate(zip(energy, power.sel(key).values,
                                                               signed_pct.sel(key).values)):
                        writer.writerow((model, offset, h, i, e, x, weight.real, weight.imag, *values,
                                         values.mean(), reference.sel(key).item(), *change, change.mean()))


def tilt(root, out):
    source = root / "P3HT_Tilt_Controls"
    energy, optics = p3ht_factors(source / "data/P3HT_forward_factors.csv")
    fig5 = read(root / "P3HT_McNeill/S_P3HT_Fig5_anomalous.csv")
    np.testing.assert_array_equal(energy, fig5[0])
    np.testing.assert_allclose(np.diagonal(optics["S"].factors, axis1=1, axis2=2).T,
                               16 + fig5[1::2] - 1j * fig5[2::2], atol=1e-9)
    for name, donor in (("S", "thiophene_S"), ("C", "carbon"), ("H", "hydrogen")):
        archive = OpticalConstants.from_hdf5(source / "data/p3ht.h5", variant="principal", response=donor)
        np.testing.assert_allclose(optics[name].at(energy), archive.at(energy), atol=1e-9)
    window = (energy >= 2465) & (energy <= 2495)
    x, y, z = np.diagonal(optics["S"].factors, axis1=1, axis2=2).T

    def projected(crystal, degrees):
        tensor = structure_factors(crystal, optics, energy, [1, 0, 0], tilt_deg=degrees, ring_sites=("S1",))
        value = tensor.values[:, 0][:, [0, 2], [0, 2]].T
        g = species_phases(crystal, [1, 0, 0])
        s = np.sin(np.deg2rad(degrees))**2
        background = g["C"] * optics["C"].factors + g["H"] * optics["H"].factors
        expected = background + g["S"] * np.stack(((1 - s) * x + s * y, z))
        np.testing.assert_allclose(value, expected, rtol=2e-9, atol=1e-8)
        return abs(value)**2, abs(background + g["S"] * ((1 - s) * y + s * x))**2

    fixed = lamellar_crystal(source / "coordinates/Kayunkid.cif")
    dudenko = lamellar_crystal(root / "P3HT_McNeill/P3HT_Dudenko.cif")
    titles = [f"{label}_{sector}" for label in ("fixed", "rigid", "adjusted")
              for sector in ("parallel", "perpendicular")]
    for angle in (20, 30):
        variants = [fixed] + [lamellar_crystal(source / f"coordinates/{key}_{angle}.cif")
                              for key in ("rigid", "adjusted")]
        raw = np.concatenate([projected(crystal, angle)[0][:, window] for crystal in variants])
        save(out / f"model_{angle}.csv",
             ",".join(["energy_eV", *(s + "_e2" for s in titles), *(s + "_ratio" for s in titles)]),
             [energy[window], *raw, *(raw / raw[:, :1])])
    angles = (0, 10, 20, 30, 40)
    reconstructions = {name: [projected(crystal, angle) for angle in angles]
                       for name, crystal in (("Kayunkid", fixed), ("Dudenko", dudenko))}
    for name, curves in reconstructions.items():
        p = curves[0][0][1]
        save(out / f"tilt_{name}.csv", ",".join(["energy_eV", "z_e2", *(f"deg{a}_e2" for a in angles)]),
             [energy, p, *(curve[0][0] for curve in curves)])
    eq, *markers = read(root / "P3HT_McNeill/Fig7_calculated_spot_checks.csv")
    checks = []
    for angle_index, marker in zip((0, 3, 4), markers, strict=True):
        keep = np.isfinite(marker)
        main, swap = reconstructions["Kayunkid"][angle_index]
        checks.extend(zip(eq[keep], np.repeat(angles[angle_index], keep.sum()), marker[keep],
                          np.interp(eq[keep], energy, main[0]), np.interp(eq[keep], energy, swap)))
    checks = np.asarray(checks)
    save(out / "tilt_spot_checks.csv", "energy_eV,tilt_deg,Fig7_digitized_e2,main_text_e2,swapped_axes_e2", checks.T)
    print("Tilt marker checks", len(checks), "median absolute % gaps",
          100 * np.median(abs(checks[:, 3:] / checks[:, 2, None] - 1), axis=0), flush=True)


def gro_crystal(path):
    lines = path.read_text().splitlines()
    if len(lines) != int(lines[1]) + 3 or len(lines[-1].split()) != 9:
        raise ValueError("expected one complete triclinic GRO snapshot in nm")
    elements = tuple(line[10:15].strip()[0] for line in lines[2:-1])
    crystal = Crystal.from_file(path, elements=elements)
    coords = np.array([[float(line[i:i + 8]) for i in (20, 28, 36)] for line in lines[2:-1]])
    box = np.fromstring(lines[-1], sep=" ")
    cell = box[[0, 5, 7, 3, 1, 8, 4, 6, 2]].reshape(3, 3)
    np.testing.assert_allclose(crystal.cell_A, cell * 10, atol=1e-10)
    np.testing.assert_allclose(crystal.positions_A, coords * 10, atol=1e-10)
    u = crystal.cell_A[:, 2] / np.linalg.norm(crystal.cell_A[:, 2])
    v = np.cross(crystal.cell_A[:, 0], u)
    v /= np.linalg.norm(v)
    transform = np.stack((u, v, np.cross(u, v)))
    return Crystal(crystal.positions_A @ transform.T, elements=elements, cell=transform @ crystal.cell_A)


def n2200(root, out):
    directory = root / "N2200"
    energy, *columns = read(directory / "calc/optics.csv")
    energy = energy[::5]
    columns = np.asarray(columns)[:, ::5]
    optics = {e: response(energy, *columns[i:i+2]) for i, e in zip(range(6, 14, 2), "CHNO")}
    optics["S"] = response(energy, 16 + columns[:6:2].T, columns[1:6:2].T)
    eo, *observation = read(directory / "calc/points.csv")

    def normalize(intensity):
        return intensity / intensity[:, :, :1].mean(axis=1, keepdims=True)

    def anisotropy(intensity):
        return (intensity[:, 0] - intensity[:, 1]) / (intensity[:, 0] + intensity[:, 1])

    observed = normalize(np.asarray(observation).reshape(2, 2, -1))
    reflection = np.array([[0, 0, 3], [0, 0, -3], [10, 0, 0], [-10, 0, 0]])
    records = []
    for name in ("anti", "syn"):
        path, = (directory / "paper").glob(f"*_{name}.gro")
        crystal = gro_crystal(path)
        np.testing.assert_equal([crystal.elements.count(e) for e in "CHNOS"], [27900, 39690, 900, 1800, 900])
        tensor = np.concatenate([structure_factors(crystal, optics, energy[i:i+8], reflection).values
                                 for i in range(0, len(energy), 8)])
        terms = species_phases(crystal, reflection)
        isotropic = sum(optics[e].factors[:, None] * terms[e] for e in "CHNO")
        expected = (isotropic[:, :, None, None] * np.eye(3)
                    + terms["S"][None, :, None, None] * optics["S"].factors[:, None, :, :])
        np.testing.assert_allclose(tensor, expected, rtol=1e-10, atol=2e-7)
        q = np.linalg.norm(2 * np.pi * reflection @ np.linalg.inv(crystal.cell_A), axis=1)
        print(name, "max |F − Fdirect|", abs(tensor - expected).max(), "q", q[::2], flush=True)
        diag = np.diagonal(tensor, axis1=-2, axis2=-1)
        bands = (abs(diag)**2).reshape(len(energy), 2, 2, 3).mean(axis=2)
        norm = normalize(np.stack((bands[:, 0, [0, 2]].T, bands[:, 1, [2, 0]].T)))
        save(out / f"{name}_norm.csv", "E_eV,100_par,100_perp,001_par,001_perp", [energy, *norm.reshape(4, -1)])
        predicted = np.asarray([np.interp(eo, energy, y) for y in norm.reshape(4, -1)]).reshape(2, 2, -1)
        for i, e in enumerate(eo):
            for j, h in enumerate(("100", "001")):
                records.append([name, h, e, *observed[j, :, i], *predicted[j, :, i],
                                anisotropy(observed)[j, i], anisotropy(predicted)[j, i]])
    with (out / "comparison.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("structure", "hkl_McNeill", "E_eV", "obs_parallel", "obs_perp", "model_parallel",
                         "model_perp", "obs_anisotropy", "model_anisotropy"))
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("17", "18", "19", "20"))
    parser.add_argument("input", type=Path, help="local root containing the case files")
    parser.add_argument("output", type=Path, help="new directory for derived results")
    args = parser.parse_args()
    args.output.mkdir()
    if args.case == "20":
        from _tutorial_pgbttt import ensemble

        ensemble(args.input, args.output)
    else:
        {"17": chloride, "18": tilt, "19": n2200}[args.case](args.input, args.output)


if __name__ == "__main__":
    main()
