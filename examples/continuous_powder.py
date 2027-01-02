"""Compare discrete and continuous specimen spin for a synthetic two-site crystal."""

import numpy as np

import NRSS_XRD as xrd


def main():
    """Run the same fixed rays for a counted scan and the continuous average."""
    cell = np.array([[5., 1., 0.], [0., 6., 0.], [0., 0., 7.]])
    crystal = xrd.Crystal([[0, 0, 0], [1.2, 0.4, 0.3]], cell=cell, site_ids=("A", "B"))
    optical = xrd.OpticalConstants.constant(np.diag([2. - .3j, 3. - .2j, 5. - .5j]))
    materials = {1: xrd.Material(1, "illustrative optical tensor", optical)}
    sites = xrd.SiteMap({"A": 1, "B": 1})
    rays = np.array([[0.6, 0., 0.8], [0.8, 0.6, 0.]])
    domain = xrd.FiniteDomain((6, 2, 3), cell)
    exposure = xrd.Experiment.powder_rays(rays, domain=domain, f0_mode="as_tabulated")
    poles = xrd.Texture.from_inverse_poles([[0., 0., 1.], [0., 0., -1.]], roll_deg=[0.],
                                            crystal_datum=cell[:, 0], weights=[.6, .4])
    counted = xrd.Texture.mixture([xrd.Texture.powder_2d(48, base_rotation=pose) for pose in poles.rotations],
                                   poles.weights)
    parameters = dict(experiment=exposure, beam=xrd.Beam(fields=[[1, 0, 0], [0, 1, 0]]))
    config = {"Energies": [2465., 2477.6, 2465.]}
    discrete = xrd.Diffraction(crystal, materials, sites, config, texture=counted, **parameters).run()
    continuous = xrd.Texture.powder_2d(base=poles, rtol=1e-8)
    job = xrd.Diffraction(crystal, materials, sites, config, texture=continuous, backend="auto", **parameters)
    data = job.run()
    print(data[["I_analyzed", "I_raw", "valid"]].isel(scan=1))
    print("Counted and continuous powers at the first ray", discrete.I_raw[1, 0].values, data.I_raw[1, 0].values)
    route = job.scattering_data.provenance["powder_2d"]
    print("Executed", route["executed_backend"], route["selected_methods"], "with", route["tiles"], "tiles")


if __name__ == "__main__":
    main()
