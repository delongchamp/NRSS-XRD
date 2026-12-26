"""Independent absolute line strengths and two parameterizations of one aperture."""

from dataclasses import replace

import numpy as np
import pytest
import xarray as xr

from NRSS_XRD import (
    Beam, Crystal, DetectorPanel, Diffraction, Experiment, IsolatedLines, Material,
    OpticalConstants, PanelAperture, PeakProfile, Texture, read_netcdf,
)
from NRSS_XRD.conventions import rotation, wavelength_A


def setup(backend):
    energy = 2477.6
    k = 2*np.pi / wavelength_A(energy)
    beam = Beam((1., 0., 0.), fields=[[0., 1., 0.], [0., .6, .8j]])
    panel_axes = rotation([0., 0., 1.], 9.)
    panel_origin = np.array([145., 14., 20.])
    # Place the positive order in the sensor plane near a masked column.
    ray = panel_origin / np.linalg.norm(panel_origin)
    g = k * (ray - beam.k_in)
    basis = np.column_stack((g, [-.6, .25, .31], [-.22, -.35, .44]))
    cell = 2*np.pi * np.linalg.inv(basis).T
    sites = np.array([[.0, .0, .0], [.2, .11, -.46]]) @ cell.T
    occupancy = np.array([1., .8])
    factors = np.array([1.15-.72j, .66+.48j])
    materials = {i: Material(i, f"site {i}", OpticalConstants(None, f))
                 for i, f in enumerate(factors, start=1)}
    names = ("a", "b")
    crystal = Crystal(sites, site_ids=names, cell=cell, occupancy=occupancy)
    mirrored = rotation(np.cross(g, [1., 0., 0.]), 180.)
    texture = Texture([np.eye(3), mirrored], weights=[.77, .23])
    profile = PeakProfile([.0055, .010, .008], rotation=rotation([1., .7, -.3], 24.))
    lines = IsolatedLines(profile, .050, cells_per_domain=12, hkl=[[1, 0, 0], [-1, 0, 0]])
    energies = [energy, energy-30., energy]

    def solve(experiment):
        return Diffraction(crystal, materials, dict(zip(names, materials, strict=True)),
                           {"Energies": energies}, texture=texture, beam=beam, experiment=experiment,
                           backend=backend)

    return solve, lines, beam, energies, g, ray, panel_origin, panel_axes, sites, cell, factors*occupancy, texture


def check_signed_and_aperture(backend, tmp_path):
    solve, lines, beam, energies, g, ray, origin, axes, sites, cell, f, texture = setup(backend)
    ray_experiment = Experiment.powder_rays([ray], lines=lines, f0_mode="as_tabulated")
    d = solve(ray_experiment)
    ds = d.run()
    signs = ds.hkl.values[:, 0]
    norm = 12*(2*np.pi)**3/abs(np.linalg.det(cell))
    widths = lines.profile.fwhm_Ainv / np.sqrt(8*np.log(2))
    for scan in range(len(energies)):
        q = 2*np.pi/wavelength_A(energies[scan]) * (ray-beam.k_in)
        for index, sign in enumerate(signs):
            envelope = 0.
            for pose, weight in zip(texture.rotations, texture.weights, strict=True):
                delta = q @ pose - sign*g
                principal = delta @ lines.profile.rotation
                if np.linalg.norm(delta) <= lines.support_Ainv:
                    envelope += weight * np.prod(np.exp(-.5*(principal/widths)**2) / (np.sqrt(2*np.pi)*widths))
            expected = norm * envelope * abs(np.dot(f, np.exp(-1j*sign*(sites @ g))))**2
            projection = ds.analyzer_basis_xyz.values[0] @ beam.fields([0.]).T
            np.testing.assert_allclose(ds.I_line_analyzed[index, scan, 0], expected*abs(projection)**2, rtol=2e-13)
    assert not np.allclose(ds.I_line_analyzed[0], ds.I_line_analyzed[1])
    fixed_material = IsolatedLines(lines.profile, lines.support_Ainv, cells_per_domain=12, total_cells=36,
                                   hkl=lines.hkl)
    total = solve(Experiment.powder_rays([ray], lines=fixed_material, f0_mode="as_tabulated")).run()
    np.testing.assert_allclose(total.I_analyzed, 3*ds.I_analyzed)
    assert lines.omitted_volume_mass_bound < 1e-9
    assert IsolatedLines(lines.profile, .1).omitted_volume_mass_bound < lines.omitted_volume_mass_bound

    for pitch in (.172, .075):
        mask = np.zeros((13, 15), bool)
        mask[:, 7] = True
        mask[:4, :3] = True
        panel = DetectorPanel(mask.shape, origin, [pitch, pitch], u_hat=axes[:, 1], v_hat=axes[:, 2], mask=mask)
        aperture = PanelAperture(panel, u_mm=[-.437, .486], v_mm=[-.402, .373])
        fixed = solve(Experiment.fixed_panel(panel, aperture=aperture, lines=lines, f0_mode="as_tabulated"))
        planar = fixed.run()
        radius = np.linalg.norm(g)
        azimuth = np.arctan2(ray[2], ray[1])
        sector = solve(Experiment.powder(
            [radius-.04, radius, radius+.04], [azimuth-.06, azimuth+.001, azimuth+.06],
            azimuth_zero=[0., 1., 0.], lines=lines, aperture=aperture, f0_mode="as_tabulated",
            radial_order=12, azimuth_order=20,
        )).run()
        expected = planar.solid_angle_sr.where(planar.valid[0]).sum()
        np.testing.assert_allclose(sector.solid_angle_sr.sum(("q_bin", "azimuth_bin")), expected, rtol=2e-9)
        np.testing.assert_allclose(
            sector.I_line_analyzed_integral.sum(("q_bin", "azimuth_bin")).transpose("scan", "reflection", "analyzer", "incident"),
            planar.I_line_analyzed_integral, atol=1e-11, rtol=2e-8,
        )
        np.testing.assert_allclose(planar.I_line_analyzed_integral.sum("reflection"),
                                   planar.I_analyzed_integral.sum(("v", "u")))
        np.testing.assert_array_equal(planar.I_analyzed[0], planar.I_analyzed[2])
        path = tmp_path / f"panel-{pitch}.nc"
        fixed.to_netcdf(path)
        xr.testing.assert_identical(read_netcdf(path), planar)
        fixed.release_runtime()
        np.testing.assert_array_equal(fixed.run().I_analyzed, planar.I_analyzed)


def test_signed_lines_and_shared_aperture(tmp_path):
    check_signed_and_aperture("numpy", tmp_path)


@pytest.mark.gpu
def test_signed_lines_and_shared_aperture_cuda(tmp_path):
    check_signed_and_aperture("cupy", tmp_path)


def check_admitted_tensor_tail(backend, tmp_path):
    from scipy.spatial.transform import Rotation

    from NRSS_XRD.conventions import HC_EV_A
    from test_crystal_scalar import make_cif

    cif = make_cif(tmp_path, "_space_group_name_H-M_alt 'P 1 21 1'", "C1 C 0 0 0 1")
    crystal = Crystal.from_cif(cif)
    threshold = HC_EV_A/10
    beam = Beam((1., 0., 0.), fields=[[0., 1., 0.], [0., 0., 1.]])
    theta = np.pi-.043
    ray = np.array([np.cos(theta), np.sin(theta)*.6, np.sin(theta)*.8])
    g = np.linalg.solve(crystal.cell_A.T, [0., 2*np.pi, 0.])
    pose = Rotation.align_vectors((ray-beam.k_in)[None], g[None])[0].as_matrix()
    texture = Texture([pose])
    width = np.array([.014, .016, .013])
    lines = IsolatedLines(PeakProfile(width), .045, hkl=[[0, 1, 0], [0, -1, 0]])
    response = np.eye(3, dtype=complex)
    response[0, 1] = response[1, 0] = .15-.2j

    def sample(tensor):
        d = Diffraction(crystal, {1: Material(1, "contrast", OpticalConstants.constant(tensor))},
                        dict.fromkeys(crystal.site_ids, 1), {"Energies": [.99*threshold, threshold]},
                        experiment=Experiment.powder_rays([ray], lines=lines, f0_mode="as_tabulated",
                                                          analyzer_basis=[0., 1., 0.]),
                        texture=texture, beam=beam, backend=backend)
        return d.run()

    tensor = sample(response)
    scalar = sample(1.)
    sign = np.flatnonzero((tensor.hkl.values == [0, 1, 0]).all(axis=1)).item()
    assert bool(tensor.line_scalar_absent[sign])
    np.testing.assert_array_equal(tensor.line_radial_center_accessible[:, sign], [False, False])
    assert tensor.line_radial_supported[:, sign].all()
    assert abs(float(tensor.line_pose_ewald_residual[0, 0, sign])) > .01
    np.testing.assert_allclose(scalar.I_line_analyzed.values, 0., atol=1e-24)
    F = 2*(response-np.eye(3))
    projected = tensor.analyzer_basis_xyz.values[0] @ pose @ F @ pose.T @ beam.fields([0.]).T
    q = 2*np.pi / wavelength_A(.99*threshold) * (ray-beam.k_in)
    principal = q @ pose-g
    sigma = width / np.sqrt(8*np.log(2))
    density = np.prod(np.exp(-.5*(principal/sigma)**2)/(np.sqrt(2*np.pi)*sigma))
    expected = density*(2*np.pi)**3/np.linalg.det(crystal.cell_A)*abs(projected)**2
    assert expected.max() > 0.
    np.testing.assert_allclose(tensor.I_line_analyzed.values[sign, 0, 0], expected, rtol=2e-12, atol=2e-15)


def test_admitted_tensor_tail(tmp_path):
    check_admitted_tensor_tail("numpy", tmp_path)


@pytest.mark.gpu
def test_admitted_tensor_tail_cuda(tmp_path):
    check_admitted_tensor_tail("cupy", tmp_path)


def check_pitch_intersection(backend):
    solve, lines, _, _, _, _, origin, axes, *_ = setup(backend)
    plans = []
    for pitch in (.172, .075):
        mask = np.zeros((13, 15), bool)
        mask[:, 7] = True
        panel = DetectorPanel(mask.shape, origin, [pitch, pitch], u_hat=axes[:, 1], v_hat=axes[:, 2], mask=mask)
        # Select the same rectangle in physical coordinates after excluding
        # both pitches' masked central columns from their common footprint.
        aperture = PanelAperture(panel, u_mm=[-.381, -.104], v_mm=[-.307, .331])
        plans.append(solve(Experiment.fixed_panel(panel, aperture=aperture, lines=lines, f0_mode="as_tabulated")).run())
    np.testing.assert_allclose(
        *(p.solid_angle_sr.where(p.valid[0]).sum() for p in plans), rtol=5e-12,
    )
    np.testing.assert_allclose(*(p.I_line_analyzed_integral for p in plans), atol=5e-13, rtol=2e-8)


def test_common_pitch_intersection():
    check_pitch_intersection("numpy")


@pytest.mark.gpu
def test_common_pitch_intersection_cuda():
    check_pitch_intersection("cupy")


def test_isolated_panel_explicit_refinement_and_cap():
    solve, lines, _, _, _, _, origin, axes, *_ = setup("numpy")
    panel = DetectorPanel((1, 3), origin, [.172, .172], u_hat=axes[:, 1], v_hat=axes[:, 2])
    checked = replace(lines, panel_rtol=1e-7, panel_max_order=15)
    fine = solve(Experiment.fixed_panel(panel, lines=replace(lines, panel_quadrature_order=17),
                                        f0_mode="as_tabulated")).run()
    observed = solve(Experiment.fixed_panel(panel, lines=checked, f0_mode="as_tabulated")).run()
    np.testing.assert_allclose(observed.I_line_analyzed_integral, fine.I_line_analyzed_integral, rtol=1e-8)
    exhausted = replace(lines, panel_rtol=1e-15, panel_quadrature_order=1, panel_max_order=2)
    with pytest.raises(ArithmeticError, match="exhausted order 2"):
        solve(Experiment.fixed_panel(panel, lines=exhausted, f0_mode="as_tabulated")).run()


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_narrow_ewald_cap_recovered_across_pixel_boundaries_and_sectors(backend):
    from scipy.integrate import quad

    energy = 2477.6
    k = 2*np.pi/wavelength_A(energy)
    point = np.array([145., .023, 20.])
    ray = point / np.linalg.norm(point)
    beam = Beam((1., 0., 0.), fields=[[0., -ray[2], ray[1]]])
    q = k*(ray-beam.k_in)
    reciprocal = np.column_stack((q, [-.6, .25, .31], [-.22, -.35, .44]))
    crystal = Crystal([[0., 0., 0.]], site_ids=["s"], cell=2*np.pi*np.linalg.inv(reciprocal).T)
    material = Material(1, "constant", OpticalConstants.constant(1.))
    width, support = 3e-5, 7.2e-5
    lines = IsolatedLines(PeakProfile([width]*3), support, hkl=[[1, 0, 0]])
    sigma = width/np.sqrt(8*np.log(2))
    step = (sigma/k)**2
    value = quad(lambda x: np.exp(-x)*(1-step*x+.5*(step*x)**2), 0., .5*(support/sigma)**2)[0]
    expected = abs(np.linalg.det(reciprocal))*value/(np.sqrt(2*np.pi)*sigma*k*k)

    def solve(experiment):
        return Diffraction(crystal, {1: material}, {"s": 1}, {"Energies": [energy]},
                           experiment=experiment, beam=beam, backend=backend).run()

    for pitch in (.172, .075):
        panel = DetectorPanel((2, 2), point+[0., .001, -.003], (pitch, pitch),
                              reference_pixel=(.5, .5), u_hat=(0, 1, 0), v_hat=(0, 0, 1))
        experiment = Experiment.fixed_panel(panel, lines=lines, f0_mode="as_tabulated")
        result = solve(experiment)
        assert np.count_nonzero(result.I_pixel_solid_angle.values > 0) >= 3
        np.testing.assert_allclose(result.I_pixel_solid_angle.sum(), expected, rtol=2e-7)
    theta = np.arctan2(ray[2], ray[1])
    radius = np.linalg.norm(q)
    sector = Experiment.powder([radius-.002, radius, radius+.002], [theta-.01, theta, theta+.01],
                               azimuth_zero=[0., 1., 0.], lines=lines, f0_mode="as_tabulated")
    result = solve(sector)
    np.testing.assert_allclose(result.I_integral.sum(), expected, rtol=2e-7)
    exhausted = replace(lines, panel_quadrature_order=1, panel_max_order=2, panel_rtol=1e-12)
    with pytest.raises(ArithmeticError, match=r"scan 0.*signed order \[1, 0, 0\].*exhausted order 2"):
        solve(Experiment.fixed_panel(panel, lines=exhausted, f0_mode="as_tabulated"))


def test_signed_pole_conditional_gauge():
    poles = [[0, 0, 1], [0, 0, -1]]
    angles = np.arange(37)*360/37+.27
    conditional = [1+.55*np.cos(np.deg2rad(17*angles)), 1+.7*np.sin(np.deg2rad(2*angles))]
    options = dict(weights=[.77, .23], conditional_weights=conditional)
    original = Texture.from_inverse_poles(poles, roll_deg=angles, crystal_datum=[1, 0, 0], **options)
    delta = 31.
    new_datum = rotation([0, 0, 1], delta) @ [1., 0., 0.]
    rebased = Texture.from_inverse_poles(
        poles, roll_deg=angles[None, :] + np.array([[delta], [-delta]]),
        crystal_datum=new_datum, **options,
    )
    np.testing.assert_allclose(rebased.rotations, original.rotations, atol=5e-15)
    np.testing.assert_array_equal(rebased.weights, original.weights)
    np.testing.assert_allclose(original.weights.reshape(2, -1).sum(axis=1), [.77, .23])


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_signed_powder_joint_rotation_covariance(backend):
    k = 2*np.pi/wavelength_A(2477.6)
    incoming = np.array([1., 0., 0.])
    ray = np.array([1., .11, .32])
    ray /= np.linalg.norm(ray)
    g = k*(ray-incoming)
    cell = 2*np.pi*np.linalg.inv(np.column_stack((g, [-.41, .4, .06], [-.13, -.02, -.42]))).T
    tensor = np.array([[.7, .3j, 1.1], [.3j, 5., -.15+.2j], [1.1, -.15+.2j, -.44]], dtype=complex)
    crystal = Crystal([[0., 0., 0.], [.3, 1.1, .4]], cell=cell)
    materials = {1: Material(1, "anisotropic", OpticalConstants.constant(tensor)),
                 2: Material(2, "resonant", OpticalConstants.constant(.31+.44j))}
    grain = Texture.spin(g, [0., 17., 83.], weights=[.8, .15, .05])
    field = np.array([0., 1., 0.])
    analyzer = np.array([0., 1., .21])
    lines = IsolatedLines(PeakProfile([.011, .013, .018]), .082, hkl=[[1, 0, 0], [-1, 0, 0]])

    def solve(pose, joint_field):
        experiment = Experiment.powder_rays([pose @ ray], lines=lines, analyzer_basis=pose @ analyzer,
                                           f0_mode="as_tabulated")
        texture = Texture(pose @ grain.rotations, weights=grain.weights)
        return Diffraction(crystal, materials, dict(zip(crystal.site_ids, materials, strict=True)),
                           {"Energies": [2477.6]}, beam=Beam(pose@incoming, joint_field), texture=texture,
                           experiment=experiment, backend=backend).run().I_line_analyzed.values

    original = solve(np.eye(3), field)
    turn = rotation(incoming, 57.)
    np.testing.assert_allclose(solve(turn, turn@field), original, atol=1e-12, rtol=1e-12)
    assert abs(solve(turn, field)-original).max() > .1*abs(original).max()
