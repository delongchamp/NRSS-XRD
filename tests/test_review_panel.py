"""Independent polarization and detector-blur controls for fixed and tracked rays."""

import numpy as np
import pytest

from NRSS_XRD import (Beam, Crystal, DetectorPanel, Diffraction, Experiment, Layer, LayerStack, LayeredScattering,
                      Material, OpticalConstants, ScatteringRegion, Texture, layered_panel, read_netcdf, reduce_panel)
from NRSS_XRD.results import write_netcdf


def born(panel, beam, *, response=1., roi=None, basis=None, texture=None, backend="numpy"):
    model = Diffraction(
        Crystal([[0, 0, 0]], site_ids=["site"]), {1: Material(1, "site", OpticalConstants.constant(response))},
        {"site": 1}, {"Energies": [2477.5, 2484.]}, beam=beam, texture=texture, backend=backend,
        experiment=Experiment.fixed_panel(panel, roi=roi, analyzer_basis=basis),
    )
    return model.run(return_xarray=False)


def check_analyzer_contract(backend):
    beam = Beam.grazing(1.6, "p")
    kin = beam.k_in
    s = np.array([0., 1., 0.])
    p = np.cross(kin, s)
    e = (s + 1j * p) / np.sqrt(2)
    pure = Beam(kin, fields=[s, p, e])
    density = Beam(kin, coherency=np.outer(e, e.conj()))
    tensor = np.array([[2-1j, .3j, -.1], [.3j, .4-1.4j, .2+.1j], [-.1, .2+.1j, .8-1j]])
    vacuum = LayerStack(Layer("air"), [Layer("film", thickness_nm=30)], Layer("sub"))
    study = ScatteringRegion("film", [[0., 0., -100.]], tensor[None])
    off_plane = DetectorPanel((1, 1), [100., 35., 15.], [1., 1.], u_hat=[0, 1, 0], v_hat=[0, 0, 1])
    normal = DetectorPanel((1, 1), [0., 0., 100.], [1., 1.])
    for sample in (off_plane, normal):
        for selection in ("scattering_plane", "surface", (0., 0., 1.)):
            b_native = born(sample, pure, response=tensor, basis=selection, backend=backend)
            layer_native = layered_panel(vacuum, [2477.5, 2484.], pure, sample, [study], analyzer_basis=selection,
                                         backend=backend, return_xarray=False)
            assert type(b_native.native["analyzer_basis_xyz"]) is type(layer_native.native["analyzer_basis_xyz"])
            b = b_native.to_xarray()
            dw = layer_native.to_xarray()
            axes = b.analyzer_basis_xyz.values[0, 0]
            ray = b.k_out_unit.values[0, 0]
            np.testing.assert_allclose(axes @ ray, 0, atol=4e-16)
            np.testing.assert_allclose(axes @ axes.T, np.eye(2), atol=4e-16)
            np.testing.assert_array_equal(b.analyzer_basis_xyz, dw.analyzer_basis_xyz)
            expected = abs(axes @ tensor @ pure.explicit_fields.T)**2
            np.testing.assert_allclose(b.I_analyzed.values[:, 0, 0], np.broadcast_to(expected, (2, 2, 3)), atol=5e-14)
            np.testing.assert_allclose(dw.I_analyzed, b.I_analyzed, atol=5e-14)
            lab_fields = tensor @ pure.explicit_fields.T
            np.testing.assert_allclose(b.I_raw.values[:, 0, 0],
                                       np.broadcast_to((abs(lab_fields)**2).sum(axis=0) - abs(ray @ lab_fields)**2, (2, 3)),
                                       atol=5e-14)
        for selected_beam in (pure, density):
            film = OpticalConstants(None, 4e-5 + 2e-6j, scope="bulk", quantity="index_decrement")
            substrate = OpticalConstants(None, 8e-5 + 4e-6j, scope="bulk", quantity="index_decrement")
            absorbing = LayerStack(Layer("air"), [Layer("film", film, thickness_nm=30)], Layer("sub", substrate))
            selection = [1., -1., .2]
            layered = layered_panel(absorbing, [2477.5], selected_beam, sample, [study], analyzer_basis=selection, backend=backend)
            rays = layered.k_out_unit.values.reshape(-1, 3)
            direct = LayeredScattering(absorbing, 2477.5, kin, rays)
            paths = direct.jones(study, return_paths=True).sum(axis=(-1, -2))[0]
            field = pure.explicit_fields.T if selected_beam is pure else e[:, None]
            change = layered.analyzer_basis_xyz.values[0, 0] @ direct.outgoing_basis[0].T
            expected = abs(change @ paths @ direct.incoming_basis @ field)**2
            np.testing.assert_allclose(layered.I_analyzed.values[0, 0, 0], expected, atol=5e-14)
            if selected_beam is density:
                np.testing.assert_allclose(layered.incident_coherency_xyz[0], np.outer(e, e.conj()), atol=1e-15)
    near_collinear = DetectorPanel((1, 1), [100., 1e-12, 0.], [1., 1.], u_hat=[0, 1, 0], v_hat=[0, 0, 1])
    along_x = Beam([1, 0, 0], [0, 1, 0])
    result = born(near_collinear, along_x, backend=backend).to_xarray()
    chosen = result.analyzer_basis_xyz.values[0, 0]
    np.testing.assert_allclose(chosen @ result.k_out_unit.values[0, 0], 0, atol=5e-16)
    np.testing.assert_allclose(chosen @ chosen.T, np.eye(2), atol=5e-16)


def test_panel_common_analyzer_basis():
    check_analyzer_contract("numpy")


@pytest.mark.gpu
def test_panel_common_analyzer_basis_cuda():
    check_analyzer_contract("cupy")


def test_tracked_jones_reproject_while_preserving_power():
    beam = Beam([1., 0., 0.], fields=[[0, 1, 1j]])
    crystal = Crystal([[0, 0, 0]], cell=np.diag([12., 13., 14.]), site_ids=["a"])
    tensor = np.array([[2-1j, .4, .3j], [.4, .7-2j, -.2], [.3j, -.2, 1.8-.5j]])
    materials = {1: Material(1, "a", OpticalConstants.constant(tensor))}

    def solve(selection):
        experiment = Experiment.track_bragg([[1, 0, 0], [-1, 0, 0]], friedel_weight=None, roll_zero_uvw=(0, 1, 0),
                                            plane_direction=(0, 0, 1), analyzer_basis=selection)
        return Diffraction(crystal, materials, {"a": 1}, {"Energies": [2477.5]}, beam=beam, experiment=experiment).run()

    base, surface = solve(None), solve("surface")
    change = surface.analyzer_basis_xyz.values @ base.analyzer_basis_xyz.values.swapaxes(-1, -2)
    np.testing.assert_allclose(surface.J_sp, change @ base.J_sp.values, atol=5e-14)
    np.testing.assert_allclose(surface.J, change @ base.J.values, atol=5e-14)
    np.testing.assert_allclose(surface.I_raw, base.I_raw, atol=6e-14)


def test_psf_requires_illuminated_support_and_uses_saved_roi(tmp_path):
    beam = Beam.grazing(1.6, "s")
    center = np.zeros((3, 3), bool)
    center[1, 1] = True
    panel = DetectorPanel((3, 3), [100., 35., 15.], [1., 1.], u_hat=[0, 1, 0], v_hat=[0, 0, 1])
    full = born(panel, beam).to_xarray()
    path = tmp_path / "cropped.nc"
    write_netcdf(born(panel, beam, roi=center).to_xarray(), path)
    crop = read_netcdf(path)
    np.testing.assert_allclose(reduce_panel(full, roi=center).I_roi, reduce_panel(crop).I_roi)
    np.testing.assert_allclose(reduce_panel(crop, psf=[[1]]).I_roi, reduce_panel(crop).I_roi)
    with pytest.raises(ValueError, match="outside computed support"):
        reduce_panel(crop, psf=np.ones((3, 3)))
    # A saved dataset from before the mask split still exposes inadequate PSF support.
    with pytest.raises(ValueError, match="outside computed support"):
        reduce_panel(crop.drop_vars(["detector_active", "illuminated"]), psf=np.ones((3, 3)))
    blurred = reduce_panel(full, roi=center, psf=np.ones((3, 3)))
    np.testing.assert_allclose(blurred.I_roi.values, 7.28778366545e-5, rtol=1e-11)
    np.testing.assert_allclose(blurred.roi_psf_support_coverage, 1.)
    np.testing.assert_allclose(blurred.roi_solid_angle_coverage, 1.)

    dead = np.zeros_like(center)
    dead[1, 0] = True
    dead_panel = DetectorPanel((3, 3), [100., 35., 15.], [1., 1.], u_hat=[0, 1, 0], v_hat=[0, 0, 1], mask=dead)
    inactive = born(dead_panel, beam).to_xarray()
    assert not inactive.valid.values[:, 1, 0].any()
    assert inactive.support.values[:, 1, 0].all()
    forward = reduce_panel(inactive, roi=center, psf=[[0, 0, 1]])
    np.testing.assert_allclose(forward.I_roi, full.I_pixel_solid_angle[:, 1, 0])
    # Applying that PSF moves every response one column right, losing the final column at the real edge.
    edge = reduce_panel(full, psf=[[0, 0, 1]])
    np.testing.assert_allclose(edge.I_detector.values[:, :, 0], 0)
    np.testing.assert_allclose(edge.I_roi, full.I_pixel_solid_angle[:, :, :-1].sum(("v", "u")))

    on_axis = Beam([1, 0, 0], [0, 1, 0])
    stopped_panel = DetectorPanel((3, 3), [100., 0., 0.], [1., 1.], beamstop_deg=.1,
                                 u_hat=[0, 1, 0], v_hat=[0, 0, 1])
    stopped = born(stopped_panel, on_axis).to_xarray()
    assert not stopped.illuminated.values[:, 1, 1].any()
    shift = reduce_panel(stopped, psf=[[0, 0, 1]])
    np.testing.assert_allclose(shift.I_detector.values[:, 1, 2], 0)


def test_equal_second_moment_populations_differ_in_power():
    panel = DetectorPanel((1, 1), [1., 0., np.sqrt(3.)], [.01, .01])
    beam = Beam([0, 0, 1], [1, 0, 0])
    response = np.diag([1., 0., 0.])
    values, means = [], []
    for angles in ([0, 90], [45, 135]):
        texture = Texture.spin([0, 0, 1], angles)
        values.append(born(panel, beam, response=response, texture=texture).to_xarray().I_raw.values[0, 0, 0, 0])
        means.append(np.average(texture.rotations @ response @ texture.rotations.swapaxes(-1, -2),
                                axis=0, weights=texture.weights))
    np.testing.assert_allclose(means[0], means[1], atol=1e-14)
    mean_power = born(panel, beam, response=means[0]).to_xarray().I_raw.values[0, 0, 0, 0]
    np.testing.assert_allclose(values + [mean_power], [.375, .4375, .1875], atol=1e-14)
