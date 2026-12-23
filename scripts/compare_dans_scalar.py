"""Compare signed scalar structure factors using independent Dans_Diffraction expansion."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns

import Dans_Diffraction as dans
from Dans_Diffraction.functions_crystallography import debyewaller
from Dans_Diffraction.functions_scattering import sf_xray_dispersion
import numpy as np

from NRSS_XRD import Crystal, Diffraction, Experiment, Material, OpticalConstants


INDICES = np.array([[1, 0, 0], [-1, 0, 0], [2, 0, 0], [-2, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 2], [-1, -1, -2]])
ENERGY = [2475., 2477.5, 2484.]
SYNTHETIC = """data_scalar
_cell_length_a 5
_cell_length_b 6
_cell_length_c 7
_cell_angle_alpha 90
_cell_angle_beta {beta}
_cell_angle_gamma {gamma}
_space_group_name_H-M_alt '{group}'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
{sites}
"""


def fixtures(directory, output):
    """Materialize three small controls and locate the two supplied organic CIFs."""
    for slug, group, beta, gamma, sites in (
        ("p1", "P 1", 90, 90, "C1 C 0.0 0.0 0.0 0.8 0.05\nS1 S 0.25 0.31 0.44 0.7 0.02"),
        ("oblique", "P 1", 101, 103, "C1 C 0.14 -0.2 0.0 1.0 0.03\nS1 S -0.25 1.31 0.74 0.5 0.07"),
        ("special", "P -1", 101, 103, "C1 C 0.0 0.0 0.0 0.7 0.09\nS1 S 0.21 0.33 0.12 0.3 0.03"),
    ):
        path = output / f"{slug}.cif"
        path.write_text(SYNTHETIC.format(group=group, beta=beta, gamma=gamma, sites=sites))
        yield path
    yield directory / "P3HT_Kayunkid.cif"
    yield directory / "P3HT_Dudenko.cif"


def nrss_plan(crystal, spectra, backend):
    species = sorted(set(crystal.elements))
    keys = dict(zip(species, range(1, len(species) + 1), strict=True))
    registry = {keys[element]: Material(keys[element], element, OpticalConstants(ENERGY, spectra[element].conj()))
                for element in species}
    return Diffraction(
        crystal, registry, {site: keys[element] for site, element in zip(crystal.site_ids, crystal.elements, strict=True)},
        {"Energies": ENERGY}, experiment=Experiment.structure_factors(INDICES, f0_mode="as_tabulated"), backend=backend,
    )


def dans_plan(other, spectra):
    uvw, elements, _, occupancy, uiso, _ = other.Structure.get()
    q = other.Cell.calculateQ(INDICES)
    qnorm = np.linalg.norm(q, axis=1)
    atom_values = np.stack([spectra[element] for element in elements], axis=0)
    array = np.broadcast_to(atom_values, (len(q), *atom_values.shape))
    thermal = debyewaller(uiso, qnorm)
    return (q, other.Cell.calculateR(uvw), array, occupancy, thermal), 2 * np.pi / qnorm


def dans_amplitudes(plan):
    q, xyz, array, occupancy, thermal = plan
    return sf_xray_dispersion(q, xyz, array, occ=occupancy, debyewaller=thermal).T.conj()


def time_calculations(path, spectra, backend, sim, params, reference):
    prepared = sim.prepare()
    methods = {
        "file_to_host_amplitude": (
            lambda: nrss_plan(Crystal.from_cif(path), spectra, backend).run().F_scalar.values,
            lambda: dans_amplitudes(dans_plan(dans.Crystal(str(path)), spectra)[0]),
        ),
        "prepared_to_host_amplitude": (
            lambda: prepared.run().to_xarray().F_scalar.values,
            lambda: dans_amplitudes(params),
        ),
    }
    results = {}
    for scope, arms in methods.items():
        for _ in range(3):
            for arm in arms:
                np.testing.assert_allclose(arm(), reference, atol=1e-10)
        order = np.random.default_rng(43).permutation(["AB"] * 8 + ["BA"] * 8).tolist()
        pairs = []
        for pair in order:
            elapsed = [None, None]
            for key in pair:
                index = "AB".index(key)
                begin = perf_counter_ns()
                values = arms[index]()
                elapsed[index] = (perf_counter_ns() - begin) / 1e6
                np.testing.assert_allclose(values, reference, atol=1e-10)
            pairs.append(elapsed)
        results[scope] = {"order": order, "pair_ms": pairs, "median_ms": np.median(pairs, axis=0).tolist()}
    return results


def compare(path, spectra, backend="numpy", timings=None):
    """Use identical form factors, occupancy and displacement law on both engines."""
    crystal = Crystal.from_cif(path)
    other = dans.Crystal(str(path))
    uvw, elements, parent_labels, occupancy, uiso, _ = other.Structure.get()
    n_sites = len(crystal.site_ids)
    assert len(uvw) == n_sites
    available = set(range(n_sites))
    worst_position = 0.0
    for index, record in enumerate(crystal.provenance.expansion):
        distances = crystal.fractional[index] - uvw
        distances -= np.rint(distances)
        candidates = [
            cand for cand in available
            if parent_labels[cand] == record.parent_id and elements[cand] == crystal.elements[index]
            and np.max(abs(distances[cand])) < 2e-7
        ]
        assert len(candidates) == 1, (path.name, record)
        matched = candidates[0]
        available.remove(matched)
        worst_position = max(worst_position, float(np.max(abs(distances[matched]))))
        np.testing.assert_allclose(crystal.occupancy[index], occupancy[matched], atol=1e-13)
        np.testing.assert_allclose(crystal.displacement_A2[index], uiso[matched] * np.eye(3), atol=1e-13)
    sim = nrss_plan(crystal, spectra, backend)
    direct = sim.run()
    params, d = dans_plan(other, spectra)
    np.testing.assert_allclose(direct.d_A, d, atol=1e-12, rtol=1e-12)
    atom_values = np.stack([spectra[element] for element in elements], axis=0)
    reference = dans_amplitudes(params)
    calculated = direct.F_scalar.to_numpy()
    bound = float(np.max(np.sum(abs(atom_values * occupancy[:, None]), axis=0)))
    precision = 1e-10 * bound
    np.testing.assert_allclose(calculated, reference, atol=precision, rtol=0)
    np.testing.assert_allclose(abs(calculated)**2, abs(reference)**2, atol=1e-10 * bound**2, rtol=1e-10)
    if timings is not None:
        timings[path.stem] = time_calculations(path, spectra, backend, sim, params, reference)
    print(
        path.name, "sites", n_sites, "frac_max", f"{worst_position:.6g}",
        "max_amplitude_residual/e", f"{abs(calculated-reference).max():.6g}",
        "max_d_residual/A", f"{abs(direct.d_A.to_numpy() - d).max():.6g}",
        "sha256", sha256(path.read_bytes()).hexdigest(),
    )
    return [
        (
            path.stem, energy, *indices, d[r], calculated[e, r].real, calculated[e, r].imag,
            reference[e, r].real, reference[e, r].imag, abs(calculated[e, r])**2, abs(reference[e, r])**2,
        )
        for e, energy in enumerate(ENERGY)
        for r, indices in enumerate(INDICES)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="packet reference/mcneill directory")
    parser.add_argument("output", type=Path, help="new bulk output directory")
    parser.add_argument("--backend", choices=("numpy", "cupy"), default="numpy")
    parser.add_argument("--timings", action="store_true", help="Record paired amplitude costs for both engines")
    args = parser.parse_args()
    args.output.mkdir()
    table_path = args.reference / "P3HT_forward_factors.csv"
    table = np.genfromtxt(table_path, names=True, delimiter=",")
    e = table["energy_eV"]
    spectra = {
        element: np.interp(ENERGY, e, table[f"{label}_f1_e"] + 1j * table[f"{label}_f2_e"])
        for element, label in (("C", "C"), ("H", "H"), ("S", "S_x"))
    }
    print("Dans_Diffraction", dans.__version__, "matched spectra", sha256(table_path.read_bytes()).hexdigest())
    timings = {} if args.timings else None
    with (args.output / "scalar.csv").open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["fixture", "energy_eV", "h", "k", "l", "d_A", "F_real", "F_imag", "Dans_real", "Dans_imag", "I", "Dans_I"])
        for path in fixtures(args.reference, args.output):
            writer.writerows(compare(path, spectra, args.backend, timings))
    if timings is not None:
        timing_report = {"arms": [f"NRSS-XRD/{args.backend}", f"Dans_Diffraction/{dans.__version__}/numpy"],
                         "cases": timings}
        (args.output / "timings.json").write_text(json.dumps(timing_report, indent=2) + "\n")


if __name__ == "__main__":
    main()
