"""Independent geometry, signed tensor, and polarization controls through the public API."""

import numpy as np
import pytest

from NRSS_XRD import (
    Beam, Crystal, Diffraction, Experiment, Material, OpticalConstants, SiteMap,
    Texture, bond_frame, combine_tensors, dft_axes, dipole_moment, euler_zyz,
    moment_from_Q, plane_frame, topology_frame, uniaxial_Q,
)


def test_local_frames_planar_ring_and_explicit_image():
    a = np.arange(5) * 2 * np.pi / 5
    positions = np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], axis=1)
    sites = ("S", "C1", "C2", "C3", "C4")
    molecule = Crystal(positions, site_ids=sites)
    ring = plane_frame(molecule, sites, along=("C2", "C3"), left_of_axis="S")
    np.testing.assert_allclose(ring.rotation.T @ ring.rotation, np.eye(3), atol=1e-14)
    np.testing.assert_allclose(ring.rotation[:, 2], [0, 0, 1], atol=1e-14)
    assert np.linalg.det(ring.rotation) == pytest.approx(1)
    assert ring.rms_A == pytest.approx(0)
    origin, endpoints = ring.arrows(2)
    np.testing.assert_allclose(np.linalg.norm(endpoints - origin, axis=1), [2, 2, 2])
    template = {"kind": "plane", "plane": sites, "along": ("C2", "C3"), "left_of_axis": "S"}
    topology = dict(zip(sites, sites, strict=True))
    np.testing.assert_allclose(topology_frame(molecule, template, topology).rotation, ring.rotation)
    perturbed = Crystal(positions + np.array([[0, 0, 0.0001]] + [[0, 0, 0]] * 4), site_ids=sites)
    assert np.max(abs(topology_frame(perturbed, template, topology).rotation - ring.rotation)) < 1e-4
    with pytest.raises(ValueError, match="exactly one site ID"):
        topology_frame(molecule, template, topology | {"C2": ["C2", "C4"]})
    periodic = Crystal([[9, 0, 0], [0, 0, 0], [9, 1, 0]], site_ids=["a", "b", "c"], cell=np.eye(3) * 10)
    frame = bond_frame(periodic, "a", "b", "c", images={"b": [1, 0, 0]})
    np.testing.assert_allclose(frame.rotation, np.eye(3))
    with pytest.raises(ValueError, match="distinct site"):
        bond_frame(periodic, "a", "b", "b")
    with pytest.raises(ValueError, match="unknown frame site"):
        bond_frame(periodic, "a", "b", "missing")
    with pytest.raises(ValueError, match="proper"):
        dft_axes([1, 0, 0], [0, 1, 0], [0, 0, -1])
    np.testing.assert_allclose(euler_zyz(90, 90, 0) @ [0, 0, 1], [0, 1, 0], atol=1e-14)


def test_tensor_moments_and_update():
    weights = [0.2, 0.6, 0.2]
    moment = dipole_moment(np.eye(3), weights)
    np.testing.assert_allclose(moment, np.diag(weights))
    np.testing.assert_allclose(moment_from_Q(uniaxial_Q([0, 1, 0], 0.4), 1), moment)
    np.testing.assert_allclose(moment_from_Q(uniaxial_Q([0, 0, 1], 1), 0), np.zeros((3, 3)))
    with pytest.raises(ValueError, match="positive semidefinite"):
        moment_from_Q(np.diag([-1, 0.2, 0.8]), 0.5)
    combined = combine_tensors(np.asarray([1., 2.]), [[1, 2j], [2, -1j]], [moment, np.eye(3)])
    np.testing.assert_allclose(combined[0], np.eye(3) * (1 + 2j) + moment)
    sim = point_sim()
    baseline = sim.run()
    with pytest.raises(ValueError, match="S must"):
        sim.update_S(1, S=1.1, axis=[1, 0, 0], weight=2, isotropic=1, coefficient=2j)
    assert sim.simulated
    sim.update_S(1, S=1, axis=[1, 0, 0], weight=2, isotropic=1, coefficient=2j)
    assert not sim.simulated
    expected = baseline.F_crystal.to_numpy() + np.diag([4j, 0, 0])
    np.testing.assert_allclose(sim.run().F_crystal, expected)


def point_sim(*, beam=None, texture=None, factor=1, frame=None, backend="numpy"):
    crystal = Crystal([[0, 0, 0]], site_ids=["site"], cell=np.diag([16.38, 7.6, 7.7]))
    registry = {1: Material(1, "point", OpticalConstants.constant(factor))}
    mapping = SiteMap({"site": 1}, tensor_frames={"site": frame} if frame else None)
    return Diffraction(
        crystal, registry, mapping, {"Energies": [2477.6]},
        experiment=Experiment.track_bragg([[1, 0, 0], [-1, 0, 0]], friedel_weight=None, roll_zero_uvw=[0, 0, 1]),
        beam=beam, texture=texture, backend=backend,
    )


def test_tracking_geometry_two_polarizations_and_masks():
    sim = point_sim(beam=Beam.grazing(1.6))
    sim.Energies = [100, 2477.6, 2484]
    sim.EAngleRotation = [0, 90, 90]
    sim.experiment = Experiment.track_bragg([[1, 0, 0], [-1, 0, 0]], friedel_weight=None, roll_zero_uvw=[0, 0, 1], normalize_at_eV=2477.6)
    ds = sim.run()
    np.testing.assert_array_equal(ds.valid[:, 0], [False, True, True])
    assert np.isnan(ds.I_raw[0]).all()
    assert np.isfinite(ds.F_crystal[0]).all()
    theta = np.arcsin(12398.419843320026 / (2 * 16.38 * 2477.6))
    assert float(ds.bragg_angle_deg[1, 0]) == pytest.approx(np.rad2deg(theta))
    exit_angle = np.rad2deg(np.arcsin(ds.k_out_unit.values[1, 0, 2]))
    assert exit_angle == pytest.approx(2 * np.rad2deg(theta) - 1.6, abs=1e-11)
    np.testing.assert_allclose(ds.I_raw[1, 0], [1, np.cos(2 * theta)**2], atol=1e-14)
    np.testing.assert_allclose(ds.I_norm[1], 1, atol=1e-14)
    rot = ds.sample_rotation.to_numpy()[1:]
    np.testing.assert_allclose(np.linalg.det(rot), 1, atol=1e-14)
    np.testing.assert_allclose(np.einsum("erij,rj->eri", rot, ds.q_xyz), ds.q_lab_xyz[1:], atol=3e-15)
    assert ds.h.to_numpy().tolist() == [1, -1]


def test_polarization_thomson_four_channels_and_circular_coherency():
    pure = np.array([1, 1j, 0]) / np.sqrt(2)
    simple = point_sim(beam=Beam(polarization=pure)).run()
    cos2 = np.cos(2 * np.deg2rad(simple.bragg_angle_deg.to_numpy()))
    np.testing.assert_allclose(simple.I_raw[..., 0], (1 + cos2**2) / 2, atol=1e-14)
    Jones = simple.J_sp.to_numpy()
    np.testing.assert_allclose(Jones[..., 0, 1], 0, atol=1e-14)
    np.testing.assert_allclose(Jones[..., 1, 0], 0, atol=1e-14)
    np.testing.assert_allclose(Jones[..., 0, 0], 1, atol=1e-14)
    np.testing.assert_allclose(Jones[..., 1, 1], cos2, atol=1e-14)
    tensor = np.array([[2, 1j, 0.3], [1j, 1, 0.1 - 0.2j], [0.3, 0.1 - 0.2j, 3]])
    projected = point_sim(beam=Beam(polarization=pure), factor=tensor).run()
    averaged = point_sim(beam=Beam(coherency=np.outer(pure, pure.conj())), factor=tensor).run()
    np.testing.assert_allclose(averaged.I_analyzed, projected.I_analyzed, atol=1e-14)
    np.testing.assert_allclose(averaged.I_raw, projected.I_raw, atol=1e-14)
    assert "J" not in averaged
    with pytest.raises(ValueError, match="positive semidefinite"):
        Beam(coherency=np.diag([1.2, -0.2, 0]))


def test_tensor_laboratory_response_stays_fixed_during_sample_motion():
    tensor = np.array([[2, 1j, 0.3], [1j, 1, 0.1 - 0.2j], [0.3, 0.1 - 0.2j, 3]])
    beam = Beam(fields=[[1, 0, 0], [0, 1, 0]])
    fixed = point_sim(beam=beam, factor=tensor, frame="lab")
    fixed.Energies = [1800, 2700]
    ds = fixed.run()
    np.testing.assert_allclose(ds.F_lab.to_numpy(), np.broadcast_to(tensor, (2, 2, 3, 3)))
    k_out = ds.k_out_unit.to_numpy()
    p = np.cross([0, 1, 0], k_out)
    outgoing = np.stack([np.broadcast_to([0, 1, 0], p.shape), p], axis=-2)
    np.testing.assert_allclose(ds.J, (outgoing @ tensor)[..., :2], atol=1e-14)
    specimen = point_sim(beam=beam, factor=tensor, frame="specimen", texture=Texture.single(euler_zyz(30, 0, 0)))
    answer = specimen.run()
    pose = answer.specimen_rotation.to_numpy()
    k_out = answer.k_out_unit.to_numpy()
    p = np.cross([0, 1, 0], k_out)
    outgoing = np.stack([np.broadcast_to([0, 1, 0], p.shape), p], axis=-2)
    np.testing.assert_allclose(answer.J, (outgoing @ pose @ tensor @ pose.swapaxes(-1, -2))[..., :2], atol=1e-14)


def test_basis_phase_reuse_and_uncached_components():
    rng = np.random.default_rng(83)
    points = rng.normal(size=(7, 3))
    q = rng.normal(size=(14, 3))
    tensor = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    tensor += tensor.T
    crystal = Crystal(points)
    mapping = {name: 1 for name in crystal.site_ids}
    sim = Diffraction(
        crystal, {1: Material(1, "scatterer", OpticalConstants.constant(tensor))}, mapping,
        {"Energies": [2476, 2477]}, experiment=Experiment.at_q(q),
    )
    baseline = sim.run()
    ref = np.array([sum(np.exp(-1j * (row @ point)) * tensor for point in points) for row in q])
    np.testing.assert_allclose(baseline.F_crystal[0], ref, atol=3e-14)
    sim.update_material(Material(1, "scatterer", OpticalConstants.constant(2 * tensor)))
    cached = sim.run()
    assert sim.scattering_data.provenance["phase_cache"]["reused"]
    np.testing.assert_allclose(cached.F_crystal[0], 2 * ref, atol=5e-14)
    sim.backend_options = {"workspace_bytes": 900}
    tiled = sim.run()
    assert not sim.scattering_data.provenance["phase_cache"]["cached"]
    np.testing.assert_allclose(tiled.F_crystal, cached.F_crystal, atol=5e-14)
    sim.experiment = Experiment.at_q(-q)
    sim.backend_options = {}
    sim.run()
    assert not sim.scattering_data.provenance["phase_cache"]["reused"]


@pytest.mark.gpu
def test_tracking_native_cuda_jones():
    tensor = np.array([[2, 1j, 0.3], [1j, 1, 0.1 - 0.2j], [0.3, 0.1 - 0.2j, 3]])
    beam = Beam(fields=[[1, 0, 0], [0, 1j, 0]])
    reference = point_sim(beam=beam, factor=tensor).run()
    gpu = point_sim(beam=beam, factor=tensor, backend="cupy")
    native = gpu.run(return_xarray=False)
    assert native.native["J"].device.id == 0
    answer = native.to_xarray()
    np.testing.assert_allclose(answer.J, reference.J, atol=5e-13)
    np.testing.assert_allclose(answer.I_raw, reference.I_raw, atol=5e-13)
