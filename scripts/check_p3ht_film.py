"""Compare conditional chloride trends and accessible orders for a Dudenko film."""

import argparse
from pathlib import Path

import gemmi
import numpy as np

from NRSS_XRD import (
    Beam, Crystal, DetectorPanel, Diffraction, Experiment, Material, OpticalConstants,
    SiteMap, euler_zyz, straight_path_absorption,
)
from NRSS_XRD.conventions import d_spacing_A, wavelength_A


def table(path):
    return np.genfromtxt(path, delimiter=",", names=True)


def host(crystal, energies):
    """Calculate finite-q Dudenko motif amplitudes with the historical ring-hole model."""
    positions = Crystal(
        crystal.positions_A, site_ids=crystal.site_ids, elements=crystal.elements, cell=crystal.cell_A,
        occupancy=crystal.occupancy, displacement_A2=np.repeat((0.08 * np.eye(3))[None], len(crystal.site_ids), axis=0),
        provenance=crystal.provenance,
    )
    ring_labels = {"C1", "C2", "C3", "C4", "S1"}
    parents = {row.site_id: row.parent_id for row in crystal.provenance.expansion}
    keys = {("C", False): 1, ("C", True): 2, ("H", False): 3, ("S", True): 4}
    registry, assignments = {}, {}
    for (element, ring), key in keys.items():
        atomic_number = gemmi.Element(element).atomic_number
        factors = np.zeros(len(energies), complex)
        if element != "H":
            factors = np.array([complex(real, -imag) for real, imag in (gemmi.cromer_liberman(atomic_number, float(e)) for e in energies)])
        factors -= 0.8 / 20 if ring else 0.0
        registry[key] = Material(key, element, OpticalConstants(energies, factors, kind="anomalous_correction"))
    for site, element in zip(crystal.site_ids, crystal.elements, strict=True):
        assignments[site] = keys[element, parents[site] in ring_labels]
    simulation = Diffraction(positions, registry, assignments, {"Energies": energies},
                             experiment=Experiment.structure_factors([[1, 0, 0], [2, 0, 0]]))
    return simulation.run()


def chloride_amplitude(h, q, depth_A, spacing_A, anomalous):
    """Use two mirror Gaussian lobes uniform within a lamella plane."""
    mode = gemmi.IT92_get_ignore_charge()
    gemmi.IT92_set_ignore_charge(False)
    try:
        elastic = gemmi.IT92_get_exact(gemmi.Element("Cl"), -1).calculate_sf((q / (4 * np.pi))**2)
    finally:
        gemmi.IT92_set_ignore_charge(mode)
    if depth_A is None:
        return np.zeros_like(anomalous)
    transform = (-1)**h * np.cos(2 * np.pi * h * depth_A / spacing_A) * np.exp(-0.5 * (q * 1.35)**2)
    return (0.8 * transform) * (elastic + anomalous)


def tracked_power(crystal, energies, h, amplitude, incidence, beta):
    """Apply a common tracked clearance and a straight-path layer depth average."""
    point = Crystal([[0, 0, 0]], cell=crystal.cell_A, site_ids=["cell"])
    material = Material(1, "whole cell", OpticalConstants(energies, amplitude))
    experiment = Experiment.track_bragg(
        [h, 0, 0], friedel_weight=None, roll_zero_uvw=[0, 0, 1], roll_angles_deg=np.arange(6) * 60,
    )
    simulation = Diffraction(
        point, {1: material}, {"cell": 1}, {"Energies": energies}, experiment=experiment,
        beam=Beam.grazing(incidence, "s"),
    )
    ds = simulation.run()
    alpha_out = np.rad2deg(np.arcsin(ds.k_out_unit.values[:, 0, 2]))
    mu = 40 * np.pi * beta / wavelength_A(energies)
    path = straight_path_absorption(100, mu, mu, incidence, alpha_out)
    return ds.I_raw.values[:, 0, 0] * path


def geometry(crystal, energies):
    """Check reachability and distinguish nearby stacking and chain orders."""
    hkl = [[1, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2]]
    d = d_spacing_A(crystal.cell_A, hkl)
    np.testing.assert_allclose(d, [16.37752436998, 8.18876218499, 3.79479223207, 3.85], atol=2e-10)
    two_theta = np.rad2deg(2 * np.arcsin(wavelength_A(2477.6) / (2 * d)))
    panel = DetectorPanel((168, 360), (1., 0., 0.54), (2.3 / 360, 1.08 / 168), u_hat=(0, 1, 0), v_hat=(0, 0, 1))
    panel_geometry = panel.geometry(Beam.grazing(1.6), energies[:1])
    rays = panel_geometry.k_out_unit.values
    max_angle = np.rad2deg(np.arccos(np.min(rays @ Beam.grazing(1.6).k_in)))
    assert two_theta[0] < max_angle < two_theta[2]
    print("Order d Å", d.tolist(), "required 2theta degrees", two_theta.tolist(), "panel maximum", max_angle)
    return d


def sulfur_control(crystal, energies, optical, hkl=(1, 0, 0)):
    """Run two independent sulfur responses with a labelled synthetic second environment."""
    elements = {"C": 1, "H": 2, "S": 3}
    responses = {}
    for el in ("C", "H"):
        Z = gemmi.Element(el).atomic_number
        f = np.array([complex(x, -y) for x, y in (gemmi.cromer_liberman(Z, float(e)) for e in energies)])
        responses[elements[el]] = Material(elements[el], el, OpticalConstants(energies, f, kind="anomalous_correction"))
    sulfur = np.stack([optical[f"fp_{axis}"] - 1j * optical[f"fpp_{axis}"] for axis in "xyz"], axis=-1)
    responses[3] = Material(3, "thiophene sulfur", OpticalConstants(energies, sulfur[:, None, :] * np.eye(3), kind="anomalous_correction"))
    responses[4] = Material(4, "illustrative TFSI sulfur", OpticalConstants(energies, -2.0 - 0.4j + np.zeros(len(energies)), kind="anomalous_correction"))
    sites = (*crystal.site_ids, "TFSI_S")
    extended = Crystal(np.vstack([crystal.positions_A, [3.10, 1.0, 0.5]]), cell=crystal.cell_A,
                       site_ids=sites, elements=(*crystal.elements, "S"), occupancy=np.r_[crystal.occupancy, 0.2])
    assignment = {site: elements[el] for site, el in zip(crystal.site_ids, crystal.elements, strict=True)} | {"TFSI_S": 4}
    frames = {site: euler_zyz(30, 0, 0) for site, material in assignment.items() if material == 3}
    model = Diffraction(extended, responses, SiteMap(assignment, frames=frames), {"Energies": energies},
                        experiment=Experiment.track_bragg(hkl, friedel_weight=None, roll_zero_uvw=(0, 0, 1)), beam=Beam.grazing(1.6, "p"))
    shifted = model.run().I_raw.values[:, 0, 0]
    model.update_material(Material(4, "illustrative TFSI sulfur", OpticalConstants.constant(0)))
    reference = model.run().I_raw.values[:, 0, 0]
    assert np.max(abs(shifted - reference)) > 1
    return np.stack([energies, reference, shifted], axis=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    gi = args.packet / "reference/gi"
    cif = args.packet / "reference/mcneill/P3HT_Dudenko.cif"
    crystal = Crystal.from_cif(cif, x_hkl=[1, 0, 0], z_uvw=[0, 0, 1])
    chloride = table(gi / "Cl_anomalous.csv")
    energy = chloride["energy_eV"]
    d = geometry(crystal, energy)
    factors = host(crystal, energy)
    optics = table(args.packet / "reference/layer/optics.csv")
    beta = np.interp(energy, optics["E_eV"], optics["beta_plane"])
    values = {"energy_eV": energy}
    published = table(gi / "P3HT_Cl_orders.csv")
    special = np.flatnonzero(energy == 2830)[0]
    for index, h in enumerate((1, 2)):
        for name, position in (("near", 3.12), ("quarter", d[0]/4), ("midpoint", d[0]/2), ("uniform", None)):
            ion = chloride_amplitude(h, 2 * np.pi / d[index], position, d[0], chloride["fp"] - 1j * chloride["fpp"])
            amplitude = factors.F_crystal.values[:, index] + ion[:, None, None] * np.eye(3)
            for angle in (0.8, 1.6):
                power = tracked_power(crystal, energy, h, amplitude, angle, beta)
                ratio = power / power[0]
                values[f"I{h}00_{name}_{angle:g}deg_norm"] = ratio
            prior = published[f"I{h}00_{name}_norm"][special]
            observed = ratio[special]
            print(f"({h}00) {name} 2830 eV percent change, tracked / packet integrated", (observed - 1)*100, (prior - 1)*100)
            if name in ("near", "midpoint"):
                assert np.sign(observed - 1) == np.sign(prior - 1)
    np.testing.assert_allclose(values["I100_quarter_1.6deg_norm"], values["I100_uniform_1.6deg_norm"], atol=2e-14)
    args.output.mkdir()
    np.savetxt(args.output / "chloride-tracked.csv", np.column_stack(list(values.values())), delimiter=",", header=",".join(values), comments="")
    optical = table(gi / "S_anomalous.csv")
    np.savetxt(args.output / "sulfur-environments.csv", sulfur_control(crystal, optical["energy_eV"], optical), delimiter=",",
               header="energy_eV,neat_p3ht_e2,illustrative_tfsi_e2", comments="")


if __name__ == "__main__":
    main()
