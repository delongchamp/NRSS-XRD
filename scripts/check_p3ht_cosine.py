"""Check the unique-c P3HT (100) signed amplitudes against 4 cos(2πx)."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import gemmi
import numpy as np

from NRSS_XRD import Crystal, Diffraction, Experiment, Material, OpticalConstants


def check(path, optics):
    energy = optics["energy_eV"]
    factors = {el: optics[f"{el}_f1_e"] - 1j * optics[f"{el}_f2_e"] for el in ("C", "H", "S_z")}
    factors["S"] = factors.pop("S_z")
    block = gemmi.cif.read_file(str(path)).sole_block()
    sites = block.find("_atom_site_", ["type_symbol", "fract_x", "occupancy"])
    expected = np.zeros(len(energy), complex)
    for el, x, occupancy in sites:
        expected += 4 * np.cos(2 * np.pi * gemmi.cif.as_number(x)) * gemmi.cif.as_number(occupancy) * factors[el]
    crystal = Crystal.from_cif(path)
    materials = {i: Material(i, el, OpticalConstants(energy, value)) for i, (el, value) in enumerate(factors.items(), 1)}
    material_ids = {item.name: key for key, item in materials.items()}
    assignment = {site: material_ids[el] for site, el in zip(crystal.site_ids, crystal.elements, strict=True)}
    run = Diffraction(
        crystal, materials, assignment, {"Energies": energy},
        experiment=Experiment.structure_factors([[-1, 0, 0], [1, 0, 0]], f0_mode="as_tabulated", apply_displacements=False),
    ).run()
    reference = np.broadcast_to(expected[:, None], run.F_scalar.shape)
    np.testing.assert_allclose(run.F_scalar, reference, atol=5e-12, rtol=1e-12)
    with path.open("rb") as source:
        digest = file_digest(source, "sha256").hexdigest()
    if len(crystal.site_ids) != 4 * len(sites):
        raise AssertionError("unexpected unique-c expansion multiplicity")
    return {
        "cif": path.name, "sha256": digest, "asymmetric_sites": len(sites), "expanded_sites": len(crystal.site_ids),
        "energies": len(energy), "signed_hkl": [[-1, 0, 0], [1, 0, 0]], "d_A": run.d_A.values.tolist(),
        "max_F_residual_e": float(np.max(abs(run.F_scalar.values - reference))),
        "max_intensity_residual_e2": float(np.max(abs(run.I_raw.values - abs(reference)**2))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    args = parser.parse_args()
    source = args.packet / "reference/mcneill"
    optics = np.genfromtxt(source / "P3HT_forward_factors.csv", delimiter=",", names=True)
    print(json.dumps([check(source / f"P3HT_{name}.cif", optics) for name in ("Kayunkid", "Dudenko")], indent=2))


if __name__ == "__main__":
    main()
