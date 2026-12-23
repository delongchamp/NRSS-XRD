"""Calculate two finite-object texture maps on fixed grazing-incidence pixels."""

import argparse
from pathlib import Path

import numpy as np

from NRSS_XRD import (
    Beam, Crystal, DetectorPanel, Diffraction, Experiment, FiniteDomain,
    Material, OpticalConstants, Texture, reduce_panel,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("png", nargs="?", type=Path)
    args = parser.parse_args()
    crystal = Crystal([[0, 0, 0], [1.2, 2.8, 3.4]], site_ids=("a", "b"), cell=np.diag([7., 9., 12.]))
    optical = OpticalConstants.constant(np.array([[2, 0.3j, 0], [0.3j, 0.8, 0], [0, 0, 1 - 0.4j]]))
    beam = Beam.grazing(1.6)
    panel = DetectorPanel((39, 55), [117, 0, 19], [3.8, 2.3], u_hat=[0, 1, 0], v_hat=[0, 0, 1], beamstop_deg=3.)
    experiment = Experiment.fixed_panel(panel, domain=FiniteDomain([5, 3, 7], crystal.cell_A))
    model = Diffraction(
        crystal, {1: Material(1, "anisotropic dimer", optical)}, {"a": 1, "b": 1},
        {"Energies": [2477.6, 2830.]}, experiment=experiment, beam=beam,
    )
    maps = {}
    for name, texture in (("Substrate spin", Texture.powder_2d(19)), ("Isotropic powder", Texture.powder_3d(5, 9, 9))):
        model.texture = texture
        result = reduce_panel(model.run())
        maps[name] = result
        print(name, result.I_roi.values[:, 0].tolist(), result.roi_solid_angle_coverage.values.tolist())
    if args.png:
        import matplotlib.pyplot as plt

        with plt.style.context("dark_background"):
            fig, axes = plt.subplots(2, 2, figsize=(9.4, 7.6), sharex=True, sharey=True, layout="constrained")
            maximum = max(float(result.I_raw.max()) for result in maps.values())
            cmap = plt.get_cmap("viridis").with_extremes(bad="0.24")
            for row, (name, result) in enumerate(maps.items()):
                for scan, ax in enumerate(axes[row]):
                    edge = result.q_lab_corners_xyz.isel(scan=scan).values
                    mesh = ax.pcolormesh(edge[..., 1], edge[..., 2], result.I_raw.isel(scan=scan, incident=0),
                                         cmap=cmap, vmin=0, vmax=maximum, shading="flat")
                    ax.set_aspect("equal", adjustable="box")
                    ax.set_title(f"{name}, {float(result.energy_eV[scan]):g} eV")
            fig.supxlabel("Transverse $q_y$ (Å$^{-1}$)")
            fig.supylabel("Out-of-plane $q_z$ (Å$^{-1}$)")
            fig.colorbar(mesh, ax=axes, label="Unanalysed intensity (electron²)")
            fig.canvas.draw()
            for ax in axes.flat:
                origin, x, z = ax.transData.transform([[0, 0], [1, 0], [0, 1]])
                np.testing.assert_allclose(np.linalg.norm(x - origin), np.linalg.norm(z - origin), rtol=1e-13)
            fig.savefig(args.png, dpi=150)
            plt.close(fig)


if __name__ == "__main__":
    main()
