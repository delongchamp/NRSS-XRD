"""Run a signed two-site calculation with the public API."""

import numpy as np

from NRSS_XRD import Crystal, Diffraction, Experiment, Material, OpticalConstants


def build(backend="numpy"):
    """Return a dimer with opposite intensities at symmetric q samples."""
    crystal = Crystal.from_arrays([[0, 0, 0], [np.pi / 2, 0, 0]], site_ids=["A", "B"])
    return Diffraction(
        crystal=crystal,
        materials={
            1: Material(1, "real", OpticalConstants.constant(1)),
            2: Material(2, "imaginary", OpticalConstants.constant(1j)),
        },
        assignments={"A": 1, "B": 2},
        config={"Energies": [2830.0]},
        experiment=Experiment.at_q([[1, 0, 0], [-1, 0, 0]]),
        backend=backend,
    )


if __name__ == "__main__":
    sim = build()
    sim.validate_all()
    prepared = sim.prepare()
    print("Amplitudes:", sim.run().F_scalar.values)
    sim.Energies = [2829.0, 2830.0, 2829.0]
    print("Intensities:", sim.run().I_raw.values)
    print("Captured scan:", prepared.energies)
    sim.release_runtime()
