"""Replay the packet's two Yoneda point-probe traces on the production solver."""

import argparse
from pathlib import Path

import numpy as np

from NRSS_XRD import Beam, Layer, LayerStack, LayeredScattering, OpticalConstants, straight_path_absorption
from NRSS_XRD.conventions import wavelength_A


def data(path):
    return np.genfromtxt(path, names=True, delimiter=",")


def layer(name, decrement, **kwargs):
    return Layer(name, OpticalConstants(None, decrement, scope="bulk", quantity="index_decrement"), **kwargs)


def exit_rays(energy, incidence, elevation, q_parallel):
    alpha = np.deg2rad(elevation)
    c_in, c_out = np.cos(np.deg2rad(incidence)), np.cos(alpha)
    scale = 2 * np.pi / wavelength_A(energy)
    cos_azimuth = (c_in*c_in + c_out*c_out - (q_parallel/scale)**2) / (2 * c_in * c_out)
    assert np.all(abs(cos_azimuth) <= 1)
    return np.stack([c_out * cos_azimuth, c_out * np.sqrt(1 - cos_azimuth**2), np.sin(alpha)], axis=-1)


def trace(directory, label, energy, incident, backend):
    optics = data(directory / "optics.csv")
    row = optics[np.flatnonzero(optics["E_eV"] == energy)[0]]
    gt = data(directory / f"{label}_angular_trace.csv")
    elevation = gt["alpha_f_deg"]
    plane = row["delta_plane"] + 1j * row["beta_plane"]
    normal = row["delta_normal"] + 1j * row["beta_normal"]
    substrate = row["delta_Si"] + 1j * row["beta_Si"]
    stack = LayerStack(Layer("air"), [layer("P3HT", np.diag([plane, plane, normal]), thickness_nm=100)], layer("Si", substrate))
    incidence = 1.6
    kin = Beam.grazing(incidence).k_in
    rays = exit_rays(energy, incidence, elevation, 1.6557389503658133)
    solver = LayeredScattering(stack, energy, kin, rays, backend=backend)
    with solver.backend.context():
        probe = solver.backend.to_host(solver.probe("P3HT"))
    vacuum = abs(solver.outgoing_basis @ solver.incoming_basis.T)**2
    chosen = vacuum[:, :, incident]
    denominator = chosen.sum(axis=-1)
    ratio = probe[:, :, incident].sum(axis=-1) / np.where(denominator > 0, denominator, np.nan)
    np.testing.assert_allclose(ratio, gt["layered_to_vacuum"], atol=3e-10, rtol=5e-10)
    test = np.linspace(0, len(elevation) - 1, 31, dtype=int)
    small = LayeredScattering(stack, energy, kin, rays[test], backend=backend)
    nodes, weights = np.polynomial.legendre.leggauss(256)
    with small.backend.context():
        quadrature = small.backend.to_host(small.probe("P3HT", depth_A=500 * (1 + nodes), weights=weights))
    np.testing.assert_allclose(probe[test], quadrature, atol=3e-13, rtol=3e-13)
    mu = 40 * np.pi / wavelength_A(energy)
    mu_in = mu * (plane.imag + (normal.imag - plane.imag) * np.cos(np.deg2rad(incidence))**2 * incident)
    mu_out = mu * np.stack([np.full(len(elevation), plane.imag), plane.imag + (normal.imag - plane.imag) * np.cos(np.deg2rad(elevation))**2], axis=-1)
    absorp = straight_path_absorption(100, mu_in, mu_out, incidence, elevation[:, None])
    absorption = (chosen * absorp).sum(axis=-1) / np.where(denominator > 0, denominator, np.nan)
    np.testing.assert_allclose(absorption, gt["absorption_to_vacuum"], atol=3e-10, rtol=5e-10)
    peak = np.nanargmax(ratio)
    if label == "S":
        assert abs(elevation[peak] - 0.5625) < 1e-12
    print(label, backend, "rays", len(elevation), "peak exit deg", elevation[peak], "layered/vacuum", ratio[peak],
          "max rounded reference residual", np.max(abs(ratio - gt["layered_to_vacuum"])),
          "256-node max residual", np.max(abs(probe[test] - quadrature)))
    return np.stack([elevation, ratio, absorption, gt["layered_to_vacuum"]], axis=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=("numpy", "cupy"), default="numpy")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    root = args.packet / "reference/layer"
    args.output.mkdir()
    traces = {key: trace(root, key, energy, pol, args.backend) for key, energy, pol in (("S", 2477.6, 1), ("Cl", 2830., 0))}
    for edge, numbers in traces.items():
        np.savetxt(args.output / f"{edge}.csv", numbers, delimiter=",", comments="",
                   header="exit_angle_deg,layered_to_vacuum,absorption_to_vacuum,packet_layered_to_vacuum")
    if args.plot:
        import matplotlib.pyplot as plt

        with plt.style.context("dark_background"):
            fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10, 5), layout="constrained")
            for (edge, values), ax in zip(traces.items(), axes, strict=True):
                ax.plot(values[:, 0], values[:, 1], linewidth=1.8, color="xkcd:bright blue", label="Layered fields")
                ax.plot(values[:, 0], values[:, 2], linestyle="--", color="xkcd:frog green", label="Straight-path absorption")
                ax.set_title(f"{edge} edge")
                ax.set_xlabel("Exit elevation (degrees)")
                ax.grid(alpha=0.16)
            axes[0].set_ylabel("Mean point-probe power / vacuum")
            axes[1].legend(frameon=False)
            fig.savefig(args.output / "point-probe.png", dpi=150)
            plt.close(fig)


if __name__ == "__main__":
    main()
