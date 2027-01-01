"""Joint energy/pose mode and complex scattering agreement through a scan."""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from NRSS_XRD import (
    Beam, DetectorPanel, DetectorResponse, EnergySchedule, IlluminationSchedule, Layer, LayeredScattering, LayerStack,
    OpticalConstants, ScatteringRegion, prepare_layered_scan,
)
from NRSS_XRD.backends import resolve_backend
from NRSS_XRD.spectral_batch import SpectralBatch


def _spectral_case():
    initial = Beam.grazing(1.6, "s")
    s, p = initial.polarization, np.cross(initial.k_in, initial.polarization)
    fields = np.array([s, p, .6*s+.8j*p])
    rho = fields[:, :, None]*fields.conj()[:, None, :]
    beam = Beam(initial.k_in, coherency=np.concatenate([rho, (.23*rho[0]+.77*rho[2])[None]]))
    schedule = IlluminationSchedule(
        beam, EnergySchedule([2476., 2477.6, 2478.2, 2477.6]),
        angular_offsets_rad=np.deg2rad([[-.1, 0.], [.05, 0.]]), angular_zero=[0., 0., -1.],
        joint_energy_offsets_eV=[-.08, .04], weights=[.21, .79],
    )
    grid = np.array([2475., 2477.6, 2479.])
    eps = np.array([[-3.1e-4+7e-6j, -3.4e-4+3e-6j], [-4.2e-4+8e-6j, -4.7e-4+1e-5j],
                    [-4.3e-4+7e-6j, -4.9e-4+1.2e-5j]])
    tensor = np.stack([np.diag([x, x, z]) for x, z in eps])
    optic = OpticalConstants(grid, tensor, scope="bulk", quantity="susceptibility")
    stack = LayerStack(Layer("air"), [Layer("film", optic, thickness_nm=80.),
                                    Layer("seed", thickness_nm=20.)], Layer("back"))
    tensor = np.array([[[1., .13j, .3], [.13j, 2., .15], [.3, .15, .65]],
                       [[.2, .7, .1j], [.7, .3, 0.], [.1j, 0., .9]]], complex)
    xyz = [[2., .1, 1.], [-1., 2., -3.]]
    poses = Rotation.from_euler("zx", [[.2, .61], [1.7, -.4], [2.3, .05]]).as_matrix()

    def donors(energy):
        scale = (-.3+.8j)/(2477.3-energy+.8j)
        contrast = tensor.copy()
        contrast[1] *= scale
        rays = [ScatteringRegion("film", xyz, contrast, origin_A=(.3, -.4, -depth), rotation=pose,
                                 occupancy=[.8, 1.], elastic_terms={"S": [.13, 0.]}, elastic_reference_Ainv=.1)
                for pose, depth in zip(poses, [240., 500., 760.], strict=True)]
        seed = ScatteringRegion("seed", [[1.5, .3, -850.]], [.2*scale])
        return ((rays[0], seed), (rays[1], seed), rays[2])

    panel = DetectorPanel((2, 3), (145., 0., .08), (.172, .172), u_hat=(0, 1, 0), v_hat=(0, 0, 1),
                          mask=np.array([[False, False, False], [True, False, False]]))
    return stack, schedule, panel, donors


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_joint_spectral_scan_and_native_paths(backend):
    stack, light, panel, donors = _spectral_case()
    response = DetectorResponse(efficiency=.9, psf=[[.1, .75, .15]], throughput=.81)
    kwargs = dict(weights=[.31, .64, .05], analyzer_basis=[.13, 1., -.2], detector_response=response)
    checks = ["I_node_analyzed", "I_node_analyzed_integral", "node_valid", "q_lab_node_xyz",
              "node_solid_angle_sr", "coverage", "I_detector"]
    for pixels in (False, True):
        plan = prepare_layered_scan(stack, light, panel, donors, pixel_integral=pixels, **kwargs)
        expected = plan.run(backend=backend, recipe="compact", rtol=2e-6)
        actual = plan.run(backend=backend, recipe="spectral_batch", energy_block=3, pose_block=3,
                          tile_order="ray_major", rtol=2e-6)
        for key in checks:
            np.testing.assert_allclose(actual[key], expected[key], rtol=2e-8, atol=1e-13, err_msg=key)
        traces = json.loads(actual.attrs["provenance_json"])["spectral_batch_trace"]
        assert any(event["distinct_energies"] == 3 for event in traces)
        assert any(any(row[0] == 3 and row[2] == 2 for row in event["phase_shapes"]) for event in traces)
        assert traces[-1]["native_mode_shape"][0] <= 3
    rays = plan._geometry[0].k_out_unit.values[-1]
    slots = [(0, 0), (1, 1)]
    energies = [light.nodes_eV[slot] for slot in slots]
    beams = [light.beam_at(*slot) for slot in slots]
    populations = [donors(e) for e in energies]
    medium = resolve_backend(backend)
    with medium.context():
        batch = SpectralBatch(medium, stack, energies, [beam.k_in for beam in beams], populations, kwargs["weights"],
                              beams, rays, kwargs["analyzer_basis"], pose_block=3, workspace_bytes=2**23)
        _, paths = batch.evaluate(return_paths=True)
        for ei, (e, beam, members) in enumerate(zip(energies, beams, populations, strict=True)):
            single = LayeredScattering(stack, e, beam.k_in, rays, backend=backend, recipe="compact")
            for index, member in enumerate(members):
                expected = medium.to_host(single.jones(member, return_paths=True))
                actual = medium.to_host(paths[index][ei])
                np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-13)
        assert batch.trace["permittivity_upload_bytes"] < 2*rays.shape[0]*len(stack.layers)*32


@pytest.mark.gpu
def test_scan_auto_recovers_cuda_exhaustion_without_stale_output(monkeypatch):
    import cupy as cp
    from NRSS_XRD import layered_scan, spectral_batch

    stack, light, panel, donors = _spectral_case()
    plan = prepare_layered_scan(stack, light, panel, donors, weights=[.31, .64, .05])
    expected = plan.run(backend="cupy", recipe="direct")
    attempts = []

    def choose(*args, **kwargs):
        return "spectral_batch"

    def fail(*args, **kwargs):
        attempts.append("spectral_batch")
        scratch = cp.zeros(32)
        raise cp.cuda.memory.OutOfMemoryError(scratch.nbytes, scratch.nbytes)

    monkeypatch.setattr(layered_scan, "read_workflow_recipe", choose)
    monkeypatch.setattr(spectral_batch, "run_spectral_scan", fail)
    recovered = plan.run(backend="cupy", recipe="auto", recipe_registry="example.json")
    assert attempts == ["spectral_batch"]
    assert json.loads(recovered.attrs["provenance_json"])["cuda_memory_fallback"]
    for name in ("node_valid", "q_lab_node_xyz", "I_node_analyzed_integral", "coverage"):
        np.testing.assert_array_equal(recovered[name], expected[name])
