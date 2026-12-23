"""Check all Jones channels in the supported Dans_Diffraction uniaxial E1 limit."""

import numpy as np
from Dans_Diffraction import __version__ as dans_version
from Dans_Diffraction.functions_crystallography import wave2energy
from Dans_Diffraction.functions_scattering import sf_magnetic_xray_resonant

from NRSS_XRD import Crystal, Diffraction, Experiment, Material, OpticalConstants
from NRSS_XRD.conventions import wavelength_A


def main():
    """Compare two signed orders after matching wavelength, azimuth and Jones signs."""
    crystal = Crystal([[0.8, 0.2, -0.1], [2.1, 1.0, 0.7]], cell=np.diag([16.38, 7.6, 7.7]),
                      occupancy=[0.85, 0.66])
    axes = np.array([[1., 2., 3.], [-2., 1., 2.]])
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    e = 2477.6
    f0, f2 = 2 - 0.3j, 1.5 - 1.8j
    tensors = f0*np.eye(3) + f2*np.einsum("ai,aj->aij", axes, axes)
    registry = {
        key: Material(key, str(key), OpticalConstants.constant(tensors[key - 1]))
        for key in (1, 2)
    }
    experiment = Experiment.track_bragg([[1, 0, 0], [-1, 0, 0]], roll_zero_uvw=[0, 0, 1])
    sim = Diffraction(crystal, registry, dict(zip(crystal.site_ids, registry, strict=True)),
                      {"Energies": [e]}, experiment=experiment)
    ds = sim.run()
    reference_keV = wave2energy(wavelength_A(e))
    result = np.empty((2, 2, 2), complex)
    for j, q in enumerate(ds.q_xyz.values):
        # With this roll the azimuthal datum is the opposite of the
        # crystal-frame (s × q) direction. Dans sigma then has opposite sign.
        reference_axis = -np.cross([0, 0, 1], q / np.linalg.norm(q))
        for out_idx, out_label in enumerate("sp"):
            for in_idx, in_label in enumerate("sp"):
                channel = in_label + out_label
                external = sf_magnetic_xray_resonant(
                    q[None, :], crystal.positions_A, axes, reference_keV, occ=crystal.occupancy,
                    azi_ref_q=reference_axis, psi=0, polarisation=channel,
                    f0=f0.conjugate(), f1=0, f2=f2.conjugate(),
                )[0]
                result[j, out_idx, in_idx] = external.conjugate() * (-1)**channel.count("s")
    observed = ds.J_sp.values[0]
    np.testing.assert_allclose(observed, result, atol=2e-13, rtol=0)
    print("Dans_Diffraction", dans_version, "magnetic coefficient F1=0; all four Jones channels")
    print("Maximum signed complex residual in electron units", abs(observed - result).max())


if __name__ == "__main__":
    main()
