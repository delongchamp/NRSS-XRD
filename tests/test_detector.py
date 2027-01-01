"""Independent physical detector and signed elastic-ray geometry."""

import numpy as np
import pytest

from NRSS_XRD import (
    Beam, Crystal, DetectorPanel, Diffraction, Experiment, FiniteDomain, Material, OpticalConstants,
    Texture, reciprocal_detector,
)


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
    outer_edge = np.array([-5, -6, 100]) / np.linalg.norm([-5, -6, 100])
    np.testing.assert_allclose(result.q_lab_corners_xyz[0, 0, 0], 2*np.pi*10000/12398.419843320026 * (outer_edge - [0, 0, 1]))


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


def panel_control(backend="numpy"):
    positions = np.array([[0.3, -0.7, 0.2], [1.9, 1.5, -0.6]])
    response = np.array([[2, 1j, 0.3], [1j, 1, 0.1 - 0.2j], [0.3, 0.1 - 0.2j, 3]])
    crystal = Crystal(positions, site_ids=["a", "b"], cell=np.diag([5., 6., 7.]), occupancy=[0.7, 1])
    beam = Beam(fields=[[0, 1j, 0], [1, 0, 0]])
    panel = DetectorPanel((3, 5), (0, 0, 15), (2, 3), beamstop_deg=1)
    domain = FiniteDomain([2, 1, 1], crystal.cell_A, origin_A=[0.4, 0.1, 0])
    texture = Texture.spin([0, 0, 1], [0, 45, 110], weights=[1, 3, 1], valid=[True, True, False])
    experiment = Experiment.fixed_panel(panel, domain=domain, normalize_at_eV=3600)
    return Diffraction(crystal, {1: Material(1, "tensor", OpticalConstants.constant(response))}, {"a": 1, "b": 1},
                       {"Energies": [1800, 3600, 1800]}, texture=texture, experiment=experiment, beam=beam, backend=backend), response


def test_finite_domain_sign_phase_and_exact_reciprocal_limit():
    cell = np.array([[4.5, 0.2, 0], [0., 6., 0], [0., 0.2, 7.]])
    origin = np.array([0.7, 0.2, -0.9])
    domain = FiniteDomain([3, 2, 2], cell, origin_A=origin)
    h = np.array([[1, -3, 2], [0, 0, 0], [-1, 3, -2]])
    reciprocal = 2 * np.pi * h @ np.linalg.inv(cell)
    q = np.concatenate([reciprocal, reciprocal + [3e-8, -2e-9, 7e-8], np.array([[0.3, -0.2, 0.1]])])
    translations = np.indices((3, 2, 2)).reshape(3, -1).T @ cell.T + origin
    expected = np.exp(-1j * (q @ translations.T)).sum(axis=-1)
    np.testing.assert_allclose(domain.amplitude(q), expected, atol=5e-14)
    np.testing.assert_allclose(domain.amplitude(reciprocal), domain.copies * np.exp(-1j * (reciprocal @ origin)), atol=5e-14)


def test_fixed_panel_texture_agrees_with_explicit_projected_positions(tmp_path):
    model, response = panel_control()
    result = model.run()
    np.testing.assert_array_equal(result.valid[0], result.valid[2])
    assert not result.valid.values[:, 1, 2].any()
    np.testing.assert_array_equal(result.I_raw[0], result.I_raw[2])
    np.testing.assert_allclose(result.q_lab_xyz[1], 2 * result.q_lab_xyz[0])
    expected = np.zeros(result.I_raw.shape)
    q = result.q_lab_xyz.values
    kout = result.k_out_unit.values
    positions = model.crystal.positions_A + model.experiment.domain.origin_A
    positions = np.concatenate([positions, positions + model.crystal.cell_A[:, 0]])
    for rotation, mass, keep in zip(model.texture.rotations, model.texture.weights, model.texture.valid, strict=True):
        if not keep:
            continue
        phase = np.einsum("...i,ji->...j", q, positions @ rotation.T)
        amplitude = np.exp(-1j * phase) @ np.tile(model.crystal.occupancy, 2)
        emitted = rotation @ response @ rotation.T @ model.beam.explicit_fields.T
        projected = emitted - kout[..., None] * (kout @ emitted)[..., None, :]
        expected += mass * abs(amplitude[..., None])**2 * np.sum(abs(projected)**2, axis=-2)
    np.testing.assert_allclose(result.I_raw, np.where(result.valid.values[..., None], expected, np.nan), atol=3e-13)
    np.testing.assert_allclose(result.I_pixel_solid_angle, result.I_raw * result.solid_angle_sr, atol=3e-15)
    assert result.texture_coverage.item() == pytest.approx(0.8)
    np.testing.assert_allclose(result.I_norm.values[1][result.valid.values[1]], 1)
    output = tmp_path / "panel.nc"
    model.to_netcdf(output)
    from NRSS_XRD import read_netcdf
    np.testing.assert_allclose(read_netcdf(output).incident_jones_xyz, model.beam.explicit_fields)


@pytest.mark.gpu
def test_fixed_panel_native_cuda_parity():
    import cupy as cp

    cpu, _ = panel_control()
    expected = cpu.run()
    gpu, _ = panel_control("cupy")
    native = gpu.run(return_xarray=False)
    assert isinstance(native.native["I_raw"], cp.ndarray)
    observed = native.to_xarray()
    np.testing.assert_array_equal(observed.valid, expected.valid)
    np.testing.assert_allclose(observed.I_raw, expected.I_raw, atol=5e-13, rtol=1e-12)
