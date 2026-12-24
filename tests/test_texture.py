"""Independent orientation moments, metric recovery and signed roll controls."""

import numpy as np
import pytest

from NRSS_XRD import Beam, Crystal, Diffraction, Experiment, Material, OpticalConstants, Texture, joint_tilt_directions
from NRSS_XRD.conventions import reciprocal_vectors, unit_vector


def test_texture_isotropic_moments_and_distinct_spin_axes():
    isotropic = Texture.powder_3d(4, 9, 9)
    probe = unit_vector([1, 2, -3])
    vectors = isotropic.pole_vectors(probe)[:, 0]
    np.testing.assert_allclose(isotropic.weights @ vectors, 0, atol=1e-15)
    np.testing.assert_allclose((vectors.T * isotropic.weights) @ vectors, np.eye(3) / 3, atol=1e-15)
    np.testing.assert_allclose(isotropic.weights @ vectors[:, 2]**4, 1/5, atol=1e-15)
    assert isotropic.input_weight_sum == pytest.approx(1)
    fiber = Texture.fiber([0, 1, 0], [1, 0, 0], 8, crystal_datum=[1, 0, 0], specimen_datum=[0, 0, 1])
    np.testing.assert_allclose(fiber.pole_vectors([0, 1, 0])[:, 0], np.tile([1, 0, 0], (8, 1)), atol=1e-15)
    plane = Texture.powder_2d(8, axis=[0, 0, 1]).pole_vectors(probe)[:, 0]
    np.testing.assert_allclose(plane[:, 2], probe[2], atol=1e-15)
    about_beam = Texture.powder_2d(8, axis=Beam.grazing(1.6).k_in)
    np.testing.assert_allclose(about_beam.pole_vectors(probe)[:, 0] @ Beam.grazing(1.6).k_in,
                               probe @ Beam.grazing(1.6).k_in, atol=1e-15)
    assert not np.allclose(plane, about_beam.pole_vectors(probe)[:, 0])


def test_weighted_quaternions_coverage_symmetry_and_mixture():
    sample = Texture.from_quaternions([[1, 0, 0, 0], [2, 0, 0, 2]], weights=[2, 3], valid=[True, False])
    assert sample.input_weight_sum == 5
    assert sample.coverage == pytest.approx(0.4)
    np.testing.assert_allclose(sample.pole_vectors([1, 0, 0])[:, 0], [[1, 0, 0], [0, 1, 0]], atol=1e-15)
    with pytest.raises(ValueError, match="one supported"):
        _ = sample.rotation
    operations = [np.eye(3), np.diag([-1, -1, 1])]
    symmetrized = sample.symmetrized(operations)
    assert symmetrized.coverage == pytest.approx(0.4)
    assert symmetrized.input_weight_sum == 5
    mixture = Texture.mixture([sample, Texture.single()], [1, 3])
    assert mixture.coverage == pytest.approx(0.85)
    with pytest.raises(ValueError, match="proper orthonormal"):
        Texture(np.diag([1, -1, 1]))


def test_inverse_poles_metric_conditional_azimuth_and_missing_branches():
    cell = np.array([[16, 1, 0], [0, 7.8, 0], [0, 0, 7.9]])
    hkl = [[1, 0, 0], [0, 2, 0]]
    directions = np.array([unit_vector(q) for q in reciprocal_vectors(cell, hkl)])
    target = unit_vector([0.2, -0.4, 0.8])
    tilts = np.rad2deg(np.arccos(directions @ target))
    recovered = joint_tilt_directions(cell, hkl, [tilts, tilts], [1, -1])
    np.testing.assert_allclose(recovered, [target, target * [1, 1, -1]], atol=1e-15)
    texture = Texture.from_inverse_poles(recovered, roll_deg=[0, 90], crystal_datum=[1, 0, 0],
                                         weights=[2, 6], conditional_weights=[[1, 3], [3, 1]])
    np.testing.assert_allclose(texture.weights, [1/16, 3/16, 9/16, 3/16])
    assert texture.input_weight_sum == pytest.approx(8)
    np.testing.assert_allclose(texture.rotations[:, 2], np.repeat(recovered, 2, axis=0), atol=1e-15)
    probe = np.vstack([directions, (0, 0, 1)])
    np.testing.assert_allclose(texture.pole_vectors(probe)[:, :, 2], np.repeat(recovered @ probe.T, 2, axis=0), atol=1e-15)
    with pytest.raises(ValueError, match="impossible"):
        joint_tilt_directions(cell, hkl, [0, 0], 1)
    with pytest.raises(ValueError, match="branch"):
        joint_tilt_directions(cell, hkl, tilts, None)
    with pytest.raises(ValueError, match="parallel"):
        Texture.from_inverse_poles([1, 0, 0], roll_deg=[0], crystal_datum=[1, 0, 0])
    isotropic_oop = Texture.powder_3d(4, 7, 9)
    shaped = Texture.from_inverse_poles(isotropic_oop.rotations[:, 2], roll_deg=[0, 90], crystal_datum=[1, 0, 0],
                                        weights=isotropic_oop.weights, conditional_weights=[3, 1])
    xpole = shaped.pole_vectors([1, 0, 0])[:, 0]
    assert np.dot(shaped.weights, xpole[:, 0]**2) == pytest.approx(0.5)
    assert np.dot(shaped.weights, xpole[:, 2]**2) == pytest.approx(1/3)


def test_explicit_roll_averages_intensity_preserving_fixed_lab_field():
    tensor = np.array([[2, 1j, 0.3], [1j, 1, 0.1 - 0.2j], [0.3, 0.1 - 0.2j, 3]])
    crystal = Crystal([[0.2, 0.1, 0.3]], site_ids=["atom"], cell=np.diag([12., 10., 7.]))
    beam = Beam(fields=[[0, 1, 0], [1j, 0, 0]])
    orders = [[1, 0, 0], [-1, 0, 0]]
    model = Diffraction(crystal, {1: Material(1, "tensor", OpticalConstants.constant(tensor))}, {"atom": 1},
                        {"Energies": [2000, 2477.5]}, beam=beam,
                        experiment=Experiment.track_bragg(orders, friedel_weight=None, roll_zero_uvw=[0, 0, 1]))
    angles, weights = [0, 37, 149], [0.2, 0.7, 0.1]
    results = []
    for roll_angle in angles:
        model.experiment = Experiment.track_bragg(orders, friedel_weight=None, roll_zero_uvw=[0, 0, 1], roll_angles_deg=roll_angle)
        ds = model.run()
        results.append(ds)
        np.testing.assert_allclose(np.einsum("erij,rj->eri", ds.sample_rotation, ds.q_xyz), ds.q_lab_xyz, atol=1e-15)
    model.experiment = Experiment.track_bragg(orders, friedel_weight=None, roll_zero_uvw=[0, 0, 1], roll_angles_deg=angles, roll_weights=weights)
    averaged = model.run()
    expected = sum(weight * item.I_raw for weight, item in zip(weights, results, strict=True))
    np.testing.assert_allclose(averaged.I_raw, expected, atol=2e-14)
    from_mean = np.sum(abs(sum(weight * item.J for weight, item in zip(weights, results, strict=True)))**2, axis=2)
    np.testing.assert_allclose(averaged.I_from_mean_f, from_mean, atol=2e-14)
    assert (averaged.I_raw > averaged.I_from_mean_f).all()
    np.testing.assert_allclose(averaged.incident_jones_xyz, beam.explicit_fields, atol=1e-14)

    grid = np.arange(73) * 360 / 73
    masses = np.exp(40 * (np.cos(np.deg2rad(grid - 41)) - 1)) * (1 + 0.9 * np.sin(np.deg2rad(grid * 17)))
    model.experiment = Experiment.track_bragg(orders, friedel_weight=None, roll_zero_uvw=[0, 0, 1], roll_angles_deg=grid, roll_weights=masses)
    explicit = model.run()
    model.experiment = Experiment.track_bragg(orders, friedel_weight=None, roll_zero_uvw=[0, 0, 1], roll_angles_deg=grid, roll_weights=masses, roll_method="harmonic")
    moments = model.run()
    assert moments.roll_method_used.item() == "harmonic"
    np.testing.assert_allclose(moments.I_analyzed, explicit.I_analyzed, atol=2e-14)
    np.testing.assert_allclose(moments.J_mean, explicit.J_mean, atol=2e-14)
    model.experiment = Experiment.track_bragg(orders[0], friedel_weight=None, roll_zero_uvw=[0, 1, 0], roll_angles_deg=grid - 90, roll_weights=masses)
    rebased = model.run()
    np.testing.assert_allclose(rebased.I_raw, explicit.I_raw.isel(reflection=[0]), atol=2e-14)
    model.experiment = Experiment.track_bragg(orders, friedel_weight=None, roll_zero_uvw=[0, 0, 1], roll_angles_deg=angles, roll_method="harmonic")
    assert model.run().roll_method_used.item() == "explicit"
@pytest.mark.parametrize("cell", [np.diag([4., 5., 7.]), [[4, 1, .4], [0, 5, .3], [0, 0, 7]]])
def test_signed_pole_figure_and_grain_preview(cell):
    normal = np.array([1., 2., -3.]) / np.sqrt(14.)
    texture = Texture.from_inverse_poles([normal, -normal], roll_deg=[8, 102],
                                         crystal_datum=[0, 1, 0], weights=[3, 2], valid=[True, False])
    np.testing.assert_allclose(texture.inverse_pole_vectors(), np.repeat([normal, -normal], 2, axis=0))
    chi = np.linspace(0, np.pi, 12)
    phi = np.linspace(.1, .1 + 2*np.pi, 14)
    for kind, rows in (("hkl", [[1, 0, 0], [-1, 0, 0], [0, 2, 0]]), ("uvw", [[0, 0, 1]])):
        ds = texture.pole_figure(cell, rows, chi, phi, kind=kind)
        vectors = np.asarray(rows) @ (np.linalg.inv(cell) if kind == "hkl" else np.asarray(cell).T)
        expected = texture.rotations[:2] @ vectors.T
        for j, vec in enumerate(expected.transpose(2, 0, 1)):
            expected_chi = np.arctan2(np.linalg.norm(vec[:, :2], axis=1), vec[:, 2])
            expected_phi = .1 + (np.arctan2(vec[:, 1], vec[:, 0]) - .1) % (2*np.pi)
            hist = np.histogram2d(expected_chi, expected_phi, bins=(chi, phi), weights=[.3, .3])[0]
            np.testing.assert_allclose(ds.probability_mass[j], hist, atol=1e-15)
        np.testing.assert_allclose(ds.covered_mass, .6)
        np.testing.assert_allclose(ds.missing_mass, .4)
    assert texture.grain_preview(limit=2).pose.values.tolist() == [0, 3]


def test_random_and_shaped_pole_moments():
    mesh = Texture.powder_3d(10, 24, 1)
    chi = [0, np.pi/2, np.pi]
    phi = .11 + np.linspace(0, 2*np.pi, 9)
    rf = mesh.pole_figure(np.eye(3), [0, 0, 1], chi, phi)
    np.testing.assert_allclose(rf.density_mrd, 1., atol=2e-14)
    folded = mesh.pole_figure(np.eye(3), [0, 0, 1], chi[:2], phi, fold=True)
    np.testing.assert_allclose(folded.density_mrd, 1., atol=2e-14)
    assert rf.solid_angle_sr.sum().item() == pytest.approx(4*np.pi)
    z = mesh.pole_vectors([0, 0, 1])[:, 0, 2]
    assert np.dot(mesh.weights, z**2) == pytest.approx(1/3, abs=1e-14)
    assert np.dot(mesh.weights, z**4) == pytest.approx(1/5, abs=1e-14)

    def p2(x):
        return (3*x*x-1)/2

    for count in (10, 16):
        mesh = Texture.powder_3d(count, 24, 1)
        u = mesh.pole_vectors([0, 0, 1])[:, 0]
        n = np.array([2, 3, -1])/np.sqrt(14)
        g = np.array([1, -2, -2])/3
        tex = Texture.from_inverse_poles(u, roll_deg=8. + np.linspace(0, 360, 16, endpoint=False),
                                         crystal_datum=[1, 0, 0], weights=mesh.weights*(1+.6*p2(u @ n)))
        np.testing.assert_allclose(tex.inverse_pole_vectors(), np.repeat(u, 16, axis=0), atol=1e-14)
        assert np.dot(tex.weights, p2(tex.pole_vectors(g)[:, 0, 2])) == pytest.approx(.6*p2(n @ g)/5, abs=1e-14)

    opts = dict(poles=[[0, 0, 1], [0, 1, 0]], roll_deg=[10, 100], crystal_datum=[1, 0, 0], weights=[3, 1])
    a = Texture.from_inverse_poles(**opts, conditional_weights=[[1, 3], [2, 1]])
    b = Texture.from_inverse_poles(**opts, conditional_weights=[[3, 1], [1, 2]])
    np.testing.assert_allclose(a.inverse_pole_vectors(), b.inverse_pole_vectors())
    a_bins, b_bins = (t.pole_figure(np.eye(3), [1, 0, 0], chi, phi).probability_mass.values for t in (a, b))
    np.testing.assert_allclose(a_bins.sum(axis=-1), b_bins.sum(axis=-1))
    assert abs(a_bins - b_bins).max() == pytest.approx(7/24, abs=1e-14)
    with pytest.raises(ValueError, match=r"rows \[1\]"):
        Texture.from_inverse_poles([[0, 1, 0], [1, 0, 0]], roll_deg=[0], crystal_datum=[1, 0, 0])
