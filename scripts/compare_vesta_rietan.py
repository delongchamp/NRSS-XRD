"""Compare the byte-preserved X12 exports against the current scalar implementation."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

import gemmi
import numpy as np

from NRSS_XRD import (
    Crystal, Diffraction, Experiment, Material, OpticalConstants, read_rietan_reflections, read_vesta_factors,
)
from NRSS_XRD.conventions import d_spacing_A, wavelength_A


def tables(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def orbit(operations, hkl):
    return {tuple(operation.apply_to_hkl(hkl)) for operation in operations}


def unique_match(values, operations, hkl):
    possible = orbit(operations, hkl).intersection(values)
    if len(possible) > 1:
        raise ValueError(f"multiple listing representatives for {hkl}")
    return None if not possible else values[possible.pop()]


def verify_coordinates(crystal, path):
    raw = path.read_text().splitlines()
    assert int(raw[0]) == len(raw) - 2
    atoms = [line.split() for line in raw[2:]]
    laboratory = np.array([rec[1:] for rec in atoms], dtype=float)
    frac = np.linalg.solve(crystal.cell_A, laboratory.T).T
    observed_classes = set()
    elements = np.asarray(crystal.elements)
    worst = 0.
    for position, (symbol, *_) in zip(frac, atoms, strict=True):
        relative = position - crystal.fractional
        distance = abs(relative - np.rint(relative)).max(axis=1)
        matches = np.flatnonzero((distance < 1.5e-6) & (elements == symbol))
        assert len(matches) == 1
        observed_classes.add(int(matches[0]))
        worst = max(worst, float(distance[matches[0]]))
    assert len(observed_classes) == len(crystal.site_ids)
    return worst, len(observed_classes)


def gaussian_coefficients(path, element):
    lines = path.read_text().split("Calculating structure factors...")[-1].splitlines()
    index = next(i for i, text in enumerate(lines) if text.strip().startswith(f"{element}:"))
    a = np.array(lines[index].split()[1:], dtype=float)
    b = np.array(lines[index + 1].split(), dtype=float)
    assert a.shape == b.shape == (6,)
    return a, b[:5]


def reweighting(source, crystal, fixture, operations, indices, d):
    species_geometry = {}
    for element in sorted(set(crystal.elements)):
        stem = source / "controls/species" / f"{fixture}_{element}"
        amplitudes = read_vesta_factors(stem.with_suffix(".txt"))
        a, b = gaussian_coefficients(stem.with_suffix(".log"), element)
        elastic = a[-1] + np.exp(-0.25 * b / d[:, None]**2) @ a[:5]
        native = [unique_match(amplitudes, operations, hkl) for hkl in indices]
        species_geometry[element] = np.array([np.nan if row is None else row.amplitude_e.conjugate() for row in native]) / elastic
    return species_geometry


def powder_parity(crystal, path, transform, operations, vesta, wavelength):
    rows = read_rietan_reflections(path)
    indexed = {tuple(transform.T @ row.hkl): row for row in rows}
    assert len(indexed) == len(rows) and max(row.integrated_Ical for row in rows) == 100000
    raw = []
    for hkl, powder in indexed.items():
        other = unique_match(vesta, operations, hkl)
        assert other is not None and other.two_theta_deg is not None and other.display_intensity is not None
        assert powder.multiplicity == other.multiplicity == len(orbit(operations, hkl))
        d = float(d_spacing_A(crystal.cell_A, [hkl])[0])
        theta = np.arcsin(wavelength / (2 * d))
        angle = 2 * np.rad2deg(theta)
        factor = abs(other.amplitude_e)**2 * powder.multiplicity / (2 * np.sin(theta)**2 * np.cos(theta))
        sin2 = np.sin(2 * theta)**2
        raw.append((powder.d_A - d, powder.two_theta_deg - angle, powder.magnitude_e - abs(other.amplitude_e),
                    powder.integrated_Ical / 1000., other.display_intensity,
                    factor * (1 - 0.5 * sin2), factor * (1 - sin2)))
    values = np.array(raw)
    matched = 100 * values[:, 5] / values[:, 5].max()
    alternate = 100 * values[:, 6] / values[:, 6].max()
    return indexed, (np.max(abs(values[:, 0])), np.max(abs(values[:, 1])), np.max(abs(values[:, 2])),
                     np.max(abs(values[:, 3] - values[:, 4])), np.max(abs(values[:, 3] - matched)),
                     np.max(abs(values[:, 3] - alternate)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Extracted immutable X12 return")
    parser.add_argument("output", type=Path, help="Fresh writable bulk output path")
    parser.add_argument("--backend", choices=("numpy", "cupy"), default="numpy")
    args = parser.parse_args()
    source, dest = args.source.resolve(), args.output.resolve()
    if dest.is_relative_to(source):
        raise ValueError("write the comparison outside the external return")
    dest.mkdir(parents=True)
    settings = json.loads((source / "request/settings.json").read_text())
    orders, energy = settings["signed_hkl"], settings["energy_eV"]
    indices = [tuple(hkl) for hkl in orders]
    wavelengths = settings["wavelength_A"]
    np.testing.assert_allclose(wavelength_A(energy), wavelengths, rtol=1e-15)
    factors = tables(source / "request/matched-factors.csv")
    original = {(r["fixture"], float(r["energy_eV"]), tuple(int(r[axis]) for axis in "hkl")): complex(float(r["F_real"]), float(r["F_imag"]))
                for r in tables(source / "request/matched-scalar-reference.csv")}
    jobs = tables(source / "provenance/jobs.csv")
    assert len(jobs) == 60
    for job in jobs:
        path = source / job["source"]
        assert (job["exit_code"], job["stderr_bytes"], job["end_of_job"]) == ("0", "0", "1")
        assert sha256(path.read_bytes()).hexdigest() == job["lst_sha256"]
        assert path.read_text(encoding="latin1").count("*** End of job ***") == 1
    classify = Counter()
    largest = np.zeros(6)
    rows = []
    sites = count_powder = 0
    max_fraction = max_production = max_reweighting = max_d = 0.
    suffix = {"P3HT_Dudenko": "D", "P3HT_Kayunkid": "K", "p1": "P", "oblique": "O", "special": "S"}
    for case in settings["fixtures"]:
        cif = source / "request" / case["file"]
        name = cif.stem
        crystal = Crystal.from_cif(cif)
        assert crystal.provenance.source_sha256 == case["sha256"] and crystal.provenance.hall == case["hall"]
        operations = gemmi.GroupOps([gemmi.Op(item) for item in crystal.provenance.operations])
        expansion_error, site_count = verify_coordinates(crystal, source / "vesta/expanded" / f"{name}.xyz")
        max_fraction, sites = max(max_fraction, expansion_error), sites + site_count
        assert site_count == case["expanded_sites"]
        species = {element: i + 1 for i, element in enumerate(sorted(set(crystal.elements)))}
        totals = {element: np.array([complex(float(r["f1_e"]), -float(r["f2_e_extinction_positive"]))
                                    for value in energy for r in factors if r["element"] == element and float(r["energy_eV"]) == value])
                  for element in species}
        materials = {key: Material(key, element, OpticalConstants(energy, totals[element])) for element, key in species.items()}
        binding = {label: species[el] for label, el in zip(crystal.site_ids, crystal.elements, strict=True)}
        simulate = Diffraction(crystal, materials, binding, {"Energies": energy}, backend=args.backend,
                               experiment=Experiment.structure_factors(orders, f0_mode="as_tabulated"))
        generated = simulate.run()
        d = generated.d_A.values
        coefficients = reweighting(source, crystal, name, operations, indices, d)
        external = sum(totals[element][:, None] * coefficients[element] for element in species)
        transform = np.array([[-1, 0, 0], [0, 0, 1], [-1, 1, 0]]) if name.startswith("P3HT") else np.eye(3, dtype=int)
        for scan, (e, wavelength) in enumerate(zip(energy, wavelengths, strict=True)):
            slug = f"{e:.1f}".replace(".", "p")
            vesta = read_vesta_factors(source / "vesta/on" / f"{name}_{slug}.txt")
            powder_path = source / "rietan/matched" / f"T{suffix[name]}{e*10:.0f}.lst"
            powder, error = powder_parity(crystal, powder_path, transform, operations, vesta, wavelength)
            largest = np.maximum(largest, error)
            count_powder += len(powder)
            for idx, hkl in enumerate(indices):
                absent = operations.is_systematically_absent(hkl)
                reachable = wavelength <= 2 * d[idx] and not absent
                v, p = unique_match(vesta, operations, hkl), unique_match(powder, operations, hkl)
                actual = complex(generated.F_scalar.values[scan, idx])
                production_error = abs(actual - original[name, e, hkl])
                max_production = max(max_production, production_error)
                assert (v is None) == absent and (p is not None) == reachable
                classification = "absence" if absent else "reachable" if reachable else "outside_elastic_range"
                classify[classification] += 1
                f_ext = external[scan, idx]
                if absent:
                    assert abs(actual) < 1e-10 and np.isnan(f_ext)
                else:
                    assert v.hkl == hkl or v.hkl == tuple(-x for x in hkl)
                    assert (v.two_theta_deg is not None) == reachable
                    max_d = max(max_d, abs(v.d_A - d[idx]))
                    max_reweighting = max(max_reweighting, abs(f_ext - actual))
                rows.append([name, e, *hkl, classification, d[idx], None if v is None else v.line,
                             None if p is None else p.line, actual.real, actual.imag,
                             None if absent else f_ext.real, None if absent else f_ext.imag, production_error])
    assert classify == {"absence": 12, "reachable": 80, "outside_elastic_range": 28}
    assert sites == 207 and count_powder == 770
    assert max_d < 7e-7 and max_production < 1e-10 and max_reweighting < 1e-4
    assert np.all(largest[:5] < np.array([1e-5, 0.002, 0.001, 0.002, 0.002])) and largest[5] > 1.
    with (dest / "scalar-parity.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["fixture", "energy_eV", "h", "k", "l", "classification", "NRSS_d_A", "VESTA_line", "RIETAN_line",
                         "NRSS_F_real_e", "NRSS_F_imag_e", "VESTA_reweighted_F_real_e", "VESTA_reweighted_F_imag_e", "NRSS_saved_F_residual_e"])
        writer.writerows(rows)
    print(args.backend, f"{len(rows)} signed requests {dict(classify)}; {sites} sites, {count_powder} matched powder lines")
    print(f"maximum wrapped fractional coordinate difference {max_fraction:.8g}; VESTA d difference {max_d:.8g} Å")
    print(f"maximum F residual against saved NRSS {max_production:.8g} e and reweighted VESTA {max_reweighting:.8g} e")
    print(f"powder maximum d, angle, |F|, displayed intensity, matched LP, mismatched LP residuals {largest}")


if __name__ == "__main__":
    main()
