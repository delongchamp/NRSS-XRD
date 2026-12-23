"""Independent physical detector and signed elastic-ray geometry."""

import numpy as np
import pytest

from NRSS_XRD import Beam, DetectorPanel, reciprocal_detector


def test_detector_perpendicular_panel_exact_solid_angle_and_mask():
    panel = DetectorPanel((3, 5), (0, 0, 100), (2, 4))
    beam = Beam()
    result = panel.geometry(beam, [10000, 20000, 10000])
    center = result.isel(v=1, u=2)
    np.testing.assert_allclose(center.k_out_unit, [0, 0, 1])
    np.testing.assert_array_equal(center.valid, [False, False, False])
    assert float(center.solid_angle_sr) == pytest.approx(4*np.arctan(2 / (100*np.sqrt(100**2 + 1 + 4))))
    corner = result.isel(v=0, u=0)
    unit = np.array([-4, -4, 100]) / np.sqrt(10000+32)
    np.testing.assert_allclose(corner.k_out_unit, unit)
    np.testing.assert_allclose(corner.q_lab_xyz[1], 2*corner.q_lab_xyz[0])
    np.testing.assert_array_equal(corner.q_lab_xyz[2], corner.q_lab_xyz[0])
    np.testing.assert_allclose(
        corner.q_lab_xyz[0], 2*np.pi*10000/12398.419843320026 * (unit - [0, 0, 1]),
    )


def test_detector_tilted_grazing_and_signed_azimuth():
    angle = np.deg2rad(6.0)
    along = np.array([np.cos(angle), 0, np.sin(angle)])
    normal = np.array([-np.sin(angle), 0, np.cos(angle)])
    panel = DetectorPanel((3, 5), 60 * normal + [75, 1, -10], [0.6, 2.7], u_hat=along, v_hat=[0, 1, 0])
    beam = Beam.grazing(1.6)
    mask = np.ones((3, 5), bool)
    mask[2, 4] = False
    ds = panel.geometry(beam, [2700], roi=mask)
    assert ds.incidence_angle_deg == pytest.approx(1.6)
    np.testing.assert_array_less(ds.out_azimuth_deg[0], 0)
    np.testing.assert_array_less(0, ds.out_azimuth_deg[-1])
    assert not ds.valid[0, 2, 4]
    np.testing.assert_allclose(np.linalg.norm(ds.k_out_unit, axis=-1), 1, atol=1e-15)
    q = ds.q_lab_xyz.to_numpy()
    np.testing.assert_allclose(np.linalg.norm(q[0] / (2*np.pi*2700/12398.419843320026) + beam.k_in, axis=-1), 1)
    np.testing.assert_allclose(ds.q_parallel.to_numpy(), np.linalg.norm(q[..., :2], axis=-1))


def test_reciprocal_detector_flags_inaccessible_signed_ray():
    beam = Beam()
    energy = 12398.419843320026 / (2*np.pi)
    reference = [[0.8, 0, -0.4], [-0.8, 0, -0.4], [0, 0, 3]]
    answer = reciprocal_detector(reference, [energy, energy * 2], beam)
    np.testing.assert_array_equal(answer.valid, [[True, True, False], [False, False, False]])
    np.testing.assert_allclose(answer.k_out_unit[0, :2], [[0.8, 0, 0.6], [-0.8, 0, 0.6]])
