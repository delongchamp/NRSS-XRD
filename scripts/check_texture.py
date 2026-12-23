"""Replay the P3HT (100) fixed laboratory fields and roll averages."""

import argparse
from pathlib import Path

import numpy as np

from NRSS_XRD import Beam, Diffraction, Experiment, SiteMap, euler_zyz


def experiment(angles, method="explicit"):
    return Experiment.track_bragg(
        [1, 0, 0], friedel_weight=None, roll_zero_uvw=[0, 0, 1], f0_mode="as_tabulated", apply_displacements=False,
        roll_angles_deg=angles, roll_method=method,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("sidecar", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=("numpy", "cupy"), default="numpy")
    args = parser.parse_args()
    data = np.genfromtxt(args.packet / "reference/tensor/comparison.csv", names=True, delimiter=",")
    energy = data["energy_eV"]
    model = Diffraction.from_files(
        args.sidecar, config={"Energies": energy}, beam=Beam(fields=[[1, 0, 0], [0, 1, 0]]),
        experiment=experiment([0]), backend=args.backend,
    )
    model.assignments = SiteMap(model.assignments.by_site, frames={site: euler_zyz(30, 0, 0) for site in model.assignments.frames})
    fixed = model.run().I_raw.values[:, 0]
    uniform = {}
    for count in (5, 6, 36):
        model.experiment = experiment(np.arange(count) * 360 / count)
        uniform[count] = model.run()
    model.experiment = experiment(np.arange(36) * 10, "harmonic")
    moments = model.run()
    np.testing.assert_allclose(uniform[5].I_raw, uniform[36].I_raw, atol=1e-9, rtol=1e-13)
    np.testing.assert_allclose(uniform[6].I_raw, uniform[36].I_raw, atol=1e-9, rtol=1e-13)
    np.testing.assert_allclose(moments.I_raw, uniform[36].I_raw, atol=1e-9, rtol=1e-13)
    assert moments.roll_method_used.item() == "harmonic"
    reference = lambda name: np.stack([data[f"{label}_{name}_e2"] for label in ("pi", "sigma")], axis=-1)
    expected = {
        "selected": (fixed, reference("selected")),
        "uniform": (uniform[36].I_raw.values[:, 0], reference("uniform_roll")),
        "mean-f": (uniform[36].I_from_mean_f.values[:, 0], reference("uniform_average_F_first")),
    }
    for name, (observed, target) in expected.items():
        np.testing.assert_allclose(observed, target, atol=1e-5, rtol=2e-9)
        print(args.backend, name, "vs packet max abs electron²", float(np.max(abs(observed - target))))
    edge = np.flatnonzero(energy == 2477.5)[0]
    print("σ at 2477.5 eV selected/uniform/average-f-first", *(values[edge, 1] for values, _ in expected.values()))
    print("harmonic vs 36 max abs electron²", float(np.max(abs(moments.I_raw.values - uniform[36].I_raw.values))))
    np.savetxt(args.output, np.column_stack([energy, *(actual for actual, _ in expected.values())]), delimiter=",", comments="",
               header="energy_eV,selected_pi_e2,selected_sigma_e2,uniform_pi_e2,uniform_sigma_e2,mean_f_pi_e2,mean_f_sigma_e2")


if __name__ == "__main__":
    main()
