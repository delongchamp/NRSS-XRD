"""Read an ordered dispersive scan with weighted, independent grain poses."""

import argparse
import json

import numpy as np
from scipy.spatial.transform import Rotation

from NRSS_XRD import (
    Beam, DetectorPanel, EnergySchedule, IlluminationSchedule, Layer, LayerStack, OpticalConstants,
    ScatteringRegion, prepare_layered_scan,
)


def main(backend):
    source = Beam.grazing(1.6, "s")
    s, p = source.polarization, np.cross(source.k_in, source.polarization)
    jones = np.array([s, p, (s+1j*p)/np.sqrt(2)])
    pure = jones[:, :, None]*jones[:, None, :].conj()
    light = IlluminationSchedule(
        Beam(source.k_in, coherency=np.concatenate([pure, (.4*pure[0]+.6*pure[2])[None]])),
        EnergySchedule([2476., 2477.6, 2478.2, 2477.6]),
        angular_offsets_rad=[[0., 0.], [.0004, -.0002]], weights=[.29, .71],
        joint_energy_offsets_eV=[-.02, .02],
    )
    grid = [2475.9, 2477.6, 2478.3]
    response = np.array([[-3.4e-4+3e-6j,-3.8e-4+7e-6j], [-4.1e-4+8e-6j,-4.4e-4+8e-6j],
                         [-4.2e-4+9e-6j,-4.6e-4+9e-6j]])
    optics = OpticalConstants(grid, np.array([np.diag([x,x,z]) for x,z in response]),
                              scope="bulk", quantity="susceptibility")
    stack = LayerStack(Layer("air"), [Layer("film", optics, thickness_nm=100.)], Layer("substrate"))
    panel = DetectorPanel((2,3), (145., 0., .04), (.172,.172), u_hat=(0,1,0), v_hat=(0,0,1))
    positions = [[0.,0.,0.],[2.1,-3.7,2.]]
    local_tensor = np.array([[1., .14j, .2], [.14j, .54, .7], [.2, .7, .8]])
    poses = Rotation.from_euler("zx", [[.3,.25],[1.23,-.4]]).as_matrix()

    def population(energy):
        contrast = [np.eye(3), local_tensor*(-.3+.8j)/(2477.3-energy+.8j)]
        return [ScatteringRegion("film", positions, contrast, rotation=pose, origin_A=(0.,0.,-depth))
                for pose,depth in zip(poses,[240.,760.],strict=True)]

    scan = prepare_layered_scan(stack, light, panel, population, weights=[.23,.77], pixel_integral=True)
    report = scan.run(backend=backend, recipe="spectral_batch", energy_block=3, pose_block=2)
    scalar = scan.run(backend=backend, recipe="compact")
    np.testing.assert_allclose(report.I_node_analyzed_integral, scalar.I_node_analyzed_integral, rtol=1e-10, atol=1e-14)
    trace = json.loads(report.attrs["provenance_json"])["spectral_batch_trace"]
    print("energy nodes", report.node_energy_eV.values.tolist())
    print("first optical and phase tile", trace[0])
    print("analyzer integrals in electron² sr", report.I_analyzed_integral.sum(("u","v")).values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("numpy","cupy"), default="numpy")
    main(parser.parse_args().backend)
