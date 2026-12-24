"""Independent plane-stratified interface and internal field tests."""

import numpy as np
import pytest

from NRSS_XRD import (
    Beam, Crystal, DetectorPanel, FiniteDomain, Layer, LayerStack, LayeredScattering, OpticalConstants, ScatteringRegion,
    euler_zyz, layered_panel, reduce_panel,
)


def index_layer(name, decrement, *, thickness_nm=None):
    return Layer(name, OpticalConstants(None, decrement, scope="bulk", quantity="index_decrement"), thickness_nm=thickness_nm)


def direct_boundary(stack, energy, angle, polarization):
    """Solve all tangential continuity equations simultaneously for a tiny stack."""
    dielectric = np.stack([layer.permittivity(energy) for layer in stack.layers])
    count = len(dielectric)
    tangential, normal = dielectric.T
    a = np.deg2rad(angle)
    lateral2 = tangential[0] * np.cos(a)**2
    if polarization == "s":
        w = np.sqrt(tangential - lateral2)
        admittance = w
        front_scale = 1.
    else:
        w = np.sqrt(tangential * (1 - lateral2 / normal))
        admittance = w / tangential
        front_scale = np.sqrt(tangential[0].real)
    gaps = np.r_[0., np.diff(stack.interface_depth_A), 0.]
    length = 2 * np.pi * energy / 12398.419843320026
    travel = np.exp(1j * length * gaps * w)
    faces = np.empty((2 * (count - 1), 2 * count), complex)
    for boundary in range(count - 1):
        forward = np.zeros(2 * count, complex)
        flux = np.zeros_like(forward)
        offset = 2*boundary
        forward[offset:offset+4] = [travel[boundary], 1, -1, -travel[boundary + 1]]
        flux[offset:offset+4] = [travel[boundary]*admittance[boundary], -admittance[boundary],
                                -admittance[boundary + 1], travel[boundary + 1]*admittance[boundary + 1]]
        faces[offset], faces[offset+1] = forward, flux
    unknown = np.linalg.solve(faces[:, 1:-1], -front_scale * faces[:, 0])
    return np.r_[front_scale, unknown, 0].reshape(-1, 2)


@pytest.mark.parametrize("polarization", ("s", "p"))
def test_layer_two_films_match_independent_boundary_solve(polarization):
    stack = LayerStack(
        Layer("air"), [index_layer("P3HT", np.diag([4.1e-5 + 1e-6j, 4.1e-5 + 1e-6j, 3.8e-5 + 3e-6j]), thickness_nm=83),
                       index_layer("spacer", 2.9e-5 + 1e-7j, thickness_nm=37)],
        index_layer("silicon", 7.8e-5 + 1.4e-5j),
    )
    angles = np.array([.21, .48, .61, .8, 1.6, 2.7, 45.])
    modes = stack.solve(2477.6, angles, polarization)
    expected = np.stack([direct_boundary(stack, 2477.6, angle, polarization) for angle in angles])
    np.testing.assert_allclose(modes.down, expected[..., 0], atol=5e-11, rtol=5e-11)
    np.testing.assert_allclose(modes.up, expected[..., 1], atol=5e-11, rtol=5e-11)
    assert (modes.reflectivity + modes.transmissivity <= 1 + 1e-12).all()
    film = modes.field("P3HT", 400., azimuth_deg=32.)
    paths = modes.field("P3HT", 400., azimuth_deg=32., return_paths=True)
    np.testing.assert_allclose(paths.sum(axis=-2), film)
    if polarization == "p":
        assert np.max(abs(film[..., 2])) > 1.
    with pytest.raises(ValueError, match="outside layer"):
        modes.field("P3HT", 900.)


@pytest.mark.parametrize("polarization", ("s", "p"))
def test_layer_flux_fresnel_identical_split_and_thick_precision(polarization):
    air, carrier = Layer("air"), index_layer("carrier", 8e-5)
    case = LayerStack(air, [], carrier)
    angles = np.array([.2, .5, 1.2, 90.])
    bare = case.solve(2477., angles, polarization)
    np.testing.assert_allclose(bare.reflectivity + bare.transmissivity, 1., atol=1e-14)
    Fresnel = (1. - (1. - 8e-5)) / (1. + (1. - 8e-5))
    assert bare.reflectivity[-1] == pytest.approx(Fresnel**2)
    assert bare.reflectivity[0] == pytest.approx(1.) and bare.transmissivity[0] == 0.

    single = LayerStack(air, [index_layer("one", 4e-5, thickness_nm=80)], carrier).solve(2477., angles, polarization)
    split_stack = LayerStack(air, [index_layer("front", 4e-5, thickness_nm=20), index_layer("back", 4e-5, thickness_nm=60)], carrier)
    split = split_stack.solve(2477., angles, polarization)
    np.testing.assert_allclose(split.reflection, single.reflection, atol=3e-15)
    np.testing.assert_allclose(split.field("back", 500.), single.field("one", 500.), atol=3e-15)
    zero = LayerStack(air, [index_layer("zero", 0.02 + .002j, thickness_nm=0)], carrier).solve(2477., angles, polarization)
    np.testing.assert_allclose(zero.reflection, bare.reflection, atol=2e-15)
    very_thick = LayerStack(air, [index_layer("very thick", 0.03 + .002j, thickness_nm=5e6)], carrier)
    thick = very_thick.solve(2477., angles, polarization)
    assert np.isfinite(thick.field("very thick", 2e7)).all()
    assert np.max(abs(thick.field("very thick", 2e7))) == 0


def test_bulk_response_scope_active_axes_and_energy_errors():
    with pytest.raises(ValueError, match="bulk optical"):
        Layer("site", OpticalConstants.constant(1))
    with pytest.raises(ValueError, match="passive"):
        index_layer("active", 1e-4 - 1e-6j)
    tilted = np.eye(3) * 4e-5 + (np.eye(3, k=1) + np.eye(3, k=-1))*1e-6
    with pytest.raises(ValueError, match="surface-normal"):
        index_layer("tilted", tilted)
    response = OpticalConstants([2400, 2450], [1e-4+1e-6j, 2e-4+1e-6j], scope="bulk", quantity="index_decrement")
    stack = LayerStack(Layer("air"), [Layer("film", response, thickness_nm=10)], Layer("vacuum"))
    with pytest.raises(ValueError, match="film.*coverage"):
        stack.solve(2477.6, 1.6, "p")


def scattering_rays():
    alpha = np.deg2rad([.32, .59, 1.1, 2.4])
    azimuth = np.deg2rad([13, -21, 35, -40.])
    exit_rays = np.stack([np.cos(alpha)*np.cos(azimuth), np.cos(alpha)*np.sin(azimuth), np.sin(alpha)], axis=-1)
    incidence = np.deg2rad(1.6)
    return [np.cos(incidence), 0, -np.sin(incidence)], exit_rays


def test_reciprocal_jones_vacuum_phase_and_pure_mixed_fields():
    stack = LayerStack(Layer("above"), [Layer("first", thickness_nm=10), Layer("second", thickness_nm=25)], Layer("below"))
    kin, kout_valid = scattering_rays()
    kout = np.vstack([kout_valid, [0, 1, 0]])
    calc = LayeredScattering(stack, 2477.6, kin, kout)
    perturbation = np.array([[2., 0.3j, -.6], [0.3j, 0.9, 0.2+0.3j], [-.6, 0.2+0.3j, 1.7]])
    grains = (
        ScatteringRegion("first", [[0, 0, 0], [1, 2, 1.1]], [perturbation, perturbation.conj()],
                         origin_A=[3., 5., -20.], rotation=euler_zyz(18, 27, -37), occupancy=[1., .8]),
        ScatteringRegion("second", [[0, 0, 0]], [1.3 - .2j], origin_A=[1., 8., -150.]),
    )
    jones = calc.jones(grains)
    tensor = sum(np.exp(-1j * (calc.q_lab_Ainv @ item.positions_A.T)) @ (item.contrast.reshape(-1, 9) * item.occupancy[:, None]) for item in grains)
    born = calc.outgoing_basis @ tensor.reshape(-1, 3, 3) @ calc.incoming_basis.T
    np.testing.assert_allclose(jones[:-1], born[:-1], atol=9e-14)
    assert np.isnan(jones[-1]).all()
    component = (calc.incoming_basis[0] + 1j * calc.incoming_basis[1]) / np.sqrt(2)
    pure = calc.intensity(jones, fields=component)
    mixed = calc.intensity(jones, coherency=np.outer(component, component.conj()))
    np.testing.assert_allclose(pure, mixed, atol=1e-14)
    np.testing.assert_allclose(pure[:-1, :, 0], abs(jones[:-1] @ (np.array([1, 1j]) / np.sqrt(2)))**2, atol=1e-14)


def test_layer_coherent_four_paths_and_uniform_depth_gram():
    kin, kout = scattering_rays()
    stack = LayerStack(Layer("air"), [index_layer("first", 4.1e-5 + 3e-6j, thickness_nm=70),
                                     index_layer("second", 3.8e-5 + 1e-6j, thickness_nm=20)], index_layer("Si", 7.8e-5 + 1e-5j))
    calc = LayeredScattering(stack, 2477.6, kin, kout)
    F = np.array([[2+1j, -0.6j, 0.2], [-0.6j, 1.4-0.3j, -0.1], [0.2, -0.1, 3.]])
    regions = [ScatteringRegion(layer, [[0, 1, 0], [2, 0.3, 4]], [F, F.conj()], origin_A=[0, 0, origin])
               for layer, origin in (("first", -80), ("second", -735))]
    paths = calc.jones(regions, return_paths=True)
    separate = sum(calc.jones_momentum(item) for item in regions)
    np.testing.assert_allclose(paths, separate, atol=2e-14)
    np.testing.assert_allclose(paths.sum(axis=(-1, -2)), calc.jones(regions), atol=2e-14)
    assert np.max(abs(abs(paths.sum(axis=(-1, -2)))**2 - (abs(paths)**2).sum(axis=(-1, -2)))) > 0.1
    with pytest.raises(ValueError, match="outside layer"):
        calc.jones(ScatteringRegion("second", [[0, 0, -10.]], [1]))
    depths, weights = np.polynomial.legendre.leggauss(256)
    expected = calc.probe("first", F, depth_A=350 + 350*depths, weights=weights)
    np.testing.assert_allclose(calc.probe("first", F), expected, atol=1e-13, rtol=1e-13)


def test_layer_crystal_dwba_finite_repeat_partition_and_translation():
    kin, kout = scattering_rays()
    film = Layer("first", thickness_nm=12)
    deep = Layer("second", thickness_nm=14)
    vacuum = LayerStack(Layer("air"), (film, deep), Layer("bulk"))
    motif = Crystal([[0, 0, 0], [0.5, 1, 0.9]], occupancy=[1, 0.8])
    repeat = FiniteDomain((3, 2, 2), np.diag([8., 4., 5.]), origin_A=[2., 1., 0.5])
    f = np.array([1.8 + 0.4j, 0.9 - 0.3j])
    rotation = euler_zyz(18, 27, -37)
    first = ScatteringRegion.from_crystal("first", motif, f, domain=repeat, origin_A=[1, 2, -55], rotation=rotation)
    second = ScatteringRegion.from_crystal("second", motif, f, domain=repeat, origin_A=[-2, 1, -175], rotation=rotation)
    vacuum_calc = LayeredScattering(vacuum, 2477.6, kin, kout)
    basis = vacuum_calc.outgoing_basis @ vacuum_calc.incoming_basis.T
    motif_factor = np.exp(-1j * (vacuum_calc.q_lab_Ainv @ rotation @ motif.positions_A.T)) @ (f * motif.occupancy)
    shape_factor = repeat.amplitude(vacuum_calc.q_lab_Ainv @ rotation)
    phase = np.exp(-1j * (vacuum_calc.q_lab_Ainv @ np.array([[1, 2, -55], [-2, 1, -175]]).T))
    expected = (motif_factor * shape_factor * phase.sum(axis=-1))[:, None, None] * basis
    np.testing.assert_allclose(vacuum_calc.jones((first, second)), expected, atol=3e-13)
    first_film = index_layer("first", 4e-5 + 3e-6j, thickness_nm=12)
    next_film = index_layer("second", 3.8e-5 + 1e-6j, thickness_nm=14)
    stack = LayerStack(Layer("air"), (first_film, next_film), index_layer("Si", 7.8e-5 + 1e-5j))
    actual = LayeredScattering(stack, 2477.6, kin, kout)
    four = actual.jones((first, second), return_paths=True)
    np.testing.assert_allclose(four, actual.jones_momentum(first) + actual.jones_momentum(second), atol=3e-13)
    shifted = ScatteringRegion("first", first.positions_A + [0, 0, -12], first.contrast, occupancy=first.occupancy)
    assert np.max(abs(actual.jones(first) - actual.jones(shifted))) > 0.1
    at_interface = first.positions_A.copy()
    at_interface[0, 2] = -121.
    with pytest.raises(ValueError, match="outside layer"):
        actual.jones(ScatteringRegion("first", at_interface, first.contrast, occupancy=first.occupancy))


def panel_sample():
    film = index_layer("film", 4e-5 + 2e-6j, thickness_nm=70)
    second = index_layer("spacer", 3e-5 + 1e-7j, thickness_nm=55)
    stack = LayerStack(Layer("air"), [film, second], index_layer("Si", 8e-5+1e-5j))
    beam = Beam.grazing(1.6, "p")
    panel = DetectorPanel((5, 7), [115, 2, 1.5], [3, 1], u_hat=[0, 1, 0], v_hat=[0, 0, 1], beamstop_deg=0.45)
    members = [
        ScatteringRegion("film", [[0, 1.2, 0], [2.1, 0, 1.4]], [1.7-1.1j, 2+0.4j], origin_A=[1.2, 2.3, -depth],
                         rotation=euler_zyz(angle, 10, 0))
        for depth, angle in ((350, 10), (425, 120))
    ]
    return stack, beam, panel, members


def test_layered_fixed_panel_population_masks_and_double_attenuation():
    stack, beam, panel, members = panel_sample()
    answer = layered_panel(stack, [2477.6, 2830., 2477.6], beam, panel, members, weights=[1., 2.], ray_block=3)
    assert answer.I_raw.dims == ("scan", "v", "u", "incident")
    assert answer.reflectivity.dims == ("scan", "incoming_basis")
    assert not answer.valid[0, 0].any()
    np.testing.assert_array_equal(answer.I_raw[0], answer.I_raw[2])
    target = answer.isel(scan=0, v=4, u=4)
    solver = LayeredScattering(stack, 2477.6, beam.k_in, target.k_out_unit.values)
    reference = sum(mass * solver.intensity(solver.jones(region), fields=beam.fields([0.])) for mass, region in zip([1/3, 2/3], members, strict=True))
    np.testing.assert_allclose(target.I_analyzed, reference[0], atol=2e-14)
    assert reduce_panel(answer).I_roi_signal[0, 0] > 0
    with pytest.raises(ValueError, match="already includes attenuation"):
        reduce_panel(answer, attenuation=0.9)


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_layered_panel_reuses_incident_modes(backend, monkeypatch):
    stack, beam, panel, members = panel_sample()
    calls = []
    solve = LayerStack.solve

    def count(self, energy_eV, elevation_deg, polarization, **kwargs):
        calls.append((float(energy_eV), np.ndim(elevation_deg), polarization))
        return solve(self, energy_eV, elevation_deg, polarization, **kwargs)

    monkeypatch.setattr(LayerStack, "solve", count)
    result = layered_panel(stack, [2477.6], beam, panel, members, ray_block=3, backend=backend,
                           recipe="compact")
    incident = [item for item in calls if item[1] == 0]
    assert incident == [(2477.6, 0, "s"), (2477.6, 0, "p")]
    assert len(calls) == 2 + 2*((int(result.support.sum())+2)//3)
    whole = layered_panel(stack, [2477.6], beam, panel, members, ray_block=100, backend=backend,
                          recipe="compact")
    np.testing.assert_allclose(result.I_analyzed, whole.I_analyzed, rtol=1e-12, atol=1e-13)
    np.testing.assert_array_equal(result.reflectivity, whole.reflectivity)
    changed = layered_panel(stack, [2478.2], beam, panel, members, backend=backend)
    assert not np.array_equal(result.I_analyzed, changed.I_analyzed, equal_nan=True)
    assert [item for item in calls if item[0] == 2478.2 and item[1] == 0] == [(2478.2, 0, "s"), (2478.2, 0, "p")]


@pytest.mark.gpu
def test_layer_native_cuda_vector_fields():
    import cupy as cp

    stack = LayerStack(Layer("air"), [index_layer("film", 4e-5+1e-6j, thickness_nm=100)], index_layer("substrate", 7.8e-5))
    for polarization in ("s", "p"):
        angle = np.array([.45, .5, .52, .6, .71, .8, 1.6])
        plain = stack.solve(2477.6, angle, polarization)
        native = stack.solve(2477.6, angle, polarization, backend="cupy")
        assert isinstance(native.reflection, cp.ndarray)
        np.testing.assert_allclose(cp.asnumpy(native.reflection), plain.reflection, atol=1e-13)
        np.testing.assert_allclose(cp.asnumpy(native.field("film", 400)), plain.field("film", 400), atol=2e-13)
    kin, kout = scattering_rays()
    point = ScatteringRegion("film", [[0, 0, -375], [11, 4, -402]], [2+0.2j, 1.3-0.6j])
    plain = LayeredScattering(stack, 2477.6, kin, kout)
    native = LayeredScattering(stack, 2477.6, kin, kout, backend="cupy")
    result = native.jones(point)
    assert isinstance(result, cp.ndarray)
    np.testing.assert_allclose(cp.asnumpy(result), plain.jones(point), atol=2e-13)
    np.testing.assert_allclose(cp.asnumpy(native.probe("film")), plain.probe("film"), atol=2e-13)
    stack, beam, panel, members = panel_sample()
    expected = layered_panel(stack, [2477.6], beam, panel, members)
    native_panel = layered_panel(stack, [2477.6], beam, panel, members, backend="cupy", return_xarray=False)
    assert isinstance(native_panel.native["I_raw"], cp.ndarray)
    np.testing.assert_allclose(native_panel.to_xarray().I_raw, expected.I_raw, atol=2e-13)


def check_incident_reuse(backend):
    """Exercise explicit paths and populations through the installed trial."""
    energy = [2460., 2477.6, 2830.]
    active = OpticalConstants(
        energy,
        [np.diag([4e-5 + 3e-5j, 4e-5 + 3e-5j, 3e-5 + 7e-5j]),
         np.diag([5e-5 + 4e-5j, 5e-5 + 4e-5j, 3e-5 + 9e-5j]),
         np.diag([1e-4 + 8e-5j, 1e-4 + 8e-5j, 5e-5 + 1e-4j])],
        scope="bulk", quantity="index_decrement",
    )
    stack = LayerStack(
        Layer("air"),
        [Layer("front", active, thickness_nm=95),
         index_layer("deep", .03 + .015j, thickness_nm=5e5)],
        index_layer("Si", 7.8e-5 + 1e-6j),
    )
    crystal = Crystal(
        [[.1, .25, .33], [.43, .23, .61], [.71, .24, .45]],
        cell=[[8., -1.2, .5], [0., 8.9, 1.3], [0., 0., 9.8]], fractional=True,
        site_ids=("a", "b", "c"), occupancy=[.8, 1., 0.],
    )
    domain = FiniteDomain((2, 3, 1), crystal.cell_A, origin_A=[1., -2., .3])
    f = np.array([[2+1j, -0.6j, .2], [-.6j, 1.4-.3j, -.1], [.2, -.1, 3.]])
    factors = np.stack([f, f.conj(), np.eye(3)])
    first = ScatteringRegion.from_crystal("front", crystal, factors, domain=domain,
                                          origin_A=[3., -2., -100.], rotation=euler_zyz(13, 32, 28))
    opposite = ScatteringRegion.from_crystal("front", crystal, factors, domain=domain,
                                             origin_A=[3., -2., -120.], rotation=euler_zyz(193, 32, 28))
    anchors = ScatteringRegion("deep", [[1., 4., -950], [-1., 3., -951.], [3., -6., -5e6]],
                               [1.7 - .5j, .8, 1.1])
    extinguished = ScatteringRegion("front", [[2., 3., -100.]] * 2, [1., -1.])
    assert first.crystal is crystal and first.domain is domain
    assert not first.motif_contrast.flags.writeable and not first.origin_A.flags.writeable
    _, directions = scattering_rays()
    directions = np.vstack([directions, [0, 1, 0], [0, 0, -1]])
    for e, angle in [(2477.6, 1.6), (2830., .78)]:
        beam = Beam.grazing(angle, "p")
        control = LayeredScattering(stack, e, beam.k_in, directions)
        trial = LayeredScattering(stack, e, beam.k_in, directions, backend=backend, recipe="incident_reuse")
        host = trial.backend.to_host
        regions = (first, anchors)
        paths = host(trial.jones(regions, return_paths=True))
        assert trial.last_recipe == "incident_reuse"
        np.testing.assert_allclose(paths, control.jones(regions, return_paths=True), atol=1e-11, rtol=3e-12)
        np.testing.assert_allclose(paths, sum(control.jones_momentum(region) for region in regions),
                                   atol=1e-11, rtol=3e-12)
        assert np.isnan(paths[-2:]).all()
        np.testing.assert_allclose(host(trial.jones(extinguished))[:-2], 0., atol=2e-14)
        assert trial.last_recipe == "incident_reuse"
        groups = [regions, (opposite,), (extinguished,)]
        s, p = control.incoming_basis
        coherent = (s + 1j*p) / np.sqrt(2)
        density = .27 * np.outer(s, s) + .73 * np.outer(p, p)
        analyzer = np.array([0.2, 1., 0.3])
        for illumination in (dict(fields=[s, p, coherent]), dict(coherency=density)):
            opts = dict(weights=[.27, .73, 0.], analyzer_basis=analyzer, **illumination)
            expected = control.population(groups, **opts)
            actual = host(trial.population(groups, **opts))
            np.testing.assert_allclose(actual, expected, atol=2e-10, rtol=5e-12)
        shifted = ScatteringRegion("front", first.positions_A + [1.3, -.4, -5.],
                                   first.contrast * (.8+.1j), occupancy=np.linspace(0.2, .9, len(first.occupancy)))
        np.testing.assert_allclose(host(trial.jones(shifted)), control.jones(shifted), atol=2e-11, rtol=3e-12)


def test_layer_incident_reuse_and_workspace_fallback(monkeypatch):
    check_incident_reuse("numpy")
    stack, beam, panel, regions = panel_sample()
    control = layered_panel(stack, [2477.6, 2830., 2477.6], beam, panel, regions,
                            weights=[1, 2], ray_block=7)
    tested = layered_panel(stack, [2477.6, 2830., 2477.6], beam, panel, regions,
                           weights=[1, 2], ray_block=7, recipe="incident_reuse")
    for field in control.variables:
        if tested[field].dtype.kind in "fc":
            np.testing.assert_allclose(tested[field], control[field], atol=3e-12, rtol=3e-12)
        else:
            np.testing.assert_array_equal(tested[field], control[field])
    kin, directions = scattering_rays()
    calls = []
    direct = LayeredScattering._sitewise_jones

    def observed(*args, **kwargs):
        calls.append(args[1])
        return direct(*args, **kwargs)

    monkeypatch.setattr(LayeredScattering, "_sitewise_jones", observed)
    calc = LayeredScattering(stack, 2477.6, kin, directions, recipe="incident_reuse",
                             trial_workspace_bytes=1)
    calc.jones(regions[0])
    assert calc.last_recipe == "direct" and len(calls) == 1
    calc = LayeredScattering(stack, 2477.6, kin, directions, recipe="incident_reuse")
    ambient = ScatteringRegion("air", [[1., 2., 3.]], [1+0.3j])
    calc.jones(ambient)
    assert calc.last_recipe == "direct" and len(calls) == 2
    with pytest.raises(ValueError, match="outside layer"):
        calc.jones(ScatteringRegion("film", [[2., 4., -750]], [1.]))


@pytest.mark.gpu
def test_layer_incident_reuse_cuda():
    check_incident_reuse("cupy")


def test_layered_trial_exhaustion_retries_direct(monkeypatch):
    stack, beam, panel, regions = panel_sample()
    del panel
    _, directions = scattering_rays()
    plain = LayeredScattering(stack, 2477.6, beam.k_in, directions)
    trial = LayeredScattering(stack, 2477.6, beam.k_in, directions, recipe="incident_reuse")

    def exhaust(*args):
        raise MemoryError("injected device workspace exhaustion")

    monkeypatch.setattr(LayeredScattering, "_reuse_paths", exhaust)
    np.testing.assert_array_equal(trial.jones(regions), plain.jones(regions))
    assert trial.last_recipe == "direct"


def test_layered_staged_registry_uses_exact_scope(tmp_path):
    from NRSS_XRD.qualification import activate_layered_recipe, restore_layered_recipe

    stack, beam, panel, regions = panel_sample()
    del panel
    _, directions = scattering_rays()
    path = tmp_path / "staged-layered.json"

    def lookup(registry, energy=2477.6):
        return LayeredScattering(stack, energy, beam.k_in, directions,
                                 recipe="auto", recipe_registry=registry)

    def accepted_for(scope):
        # Isolated synthetic acceptance for exercising transaction and dispatch only.
        return dict(decision="promote", runtime_scope=scope, baseline="direct", winner="incident_reuse")

    calc = lookup(path)
    scope = calc.jones_recipe_scope(regions[0], return_paths=True)
    held = calc.jones_recipe_scope(regions[1], return_paths=True)
    truth = calc.jones(regions[0], return_paths=True)
    assert calc.last_recipe == "direct"

    def verify(stage):
        actual = lookup(stage)
        np.testing.assert_allclose(actual.jones(regions[0], return_paths=True), truth, atol=3e-13)
        assert actual.last_recipe == "incident_reuse"
        return actual.last_recipe

    assert activate_layered_recipe(path, scope, accepted_for(scope), verify) == "incident_reuse"
    prior = path.read_bytes()

    def rejected(stage):
        trial = lookup(stage)
        trial.jones(regions[1], return_paths=True)
        assert trial.last_recipe == "incident_reuse"
        raise ValueError("injected public postcheck failure")

    with pytest.raises(ValueError, match="injected public postcheck"):
        activate_layered_recipe(path, held, accepted_for(held), rejected)
    assert path.read_bytes() == prior
    assert verify(path) == "incident_reuse"
    for calc, region, paths in ((lookup(path), regions[1], True),
                                (lookup(path, 2830.), regions[0], True),
                                (lookup(path), regions[0], False)):
        calc.jones(region, return_paths=paths)
        assert calc.last_recipe == "direct"

    restore_layered_recipe(path, scope)
    calc = lookup(path)
    np.testing.assert_array_equal(calc.jones(regions[0], return_paths=True), truth)
    assert calc.last_recipe == "direct"


@pytest.mark.parametrize("value", [
    False, None, True, "direct", {}, {"observed_recipe": "direct"},
    {"observed_recipe": "incident_reuse", "passed": False},
    {"observed_recipe": "incident_reuse", "wall_ms": -1.},
    {"observed_recipe": "incident_reuse", "wall_ms": True},
    {"observed_recipe": "incident_reuse", "errors": [0.]},
    {"observed_recipe": "incident_reuse", "errors": {"residual": float("nan")}},
    {"observed_recipe": "incident_reuse", "errors": {"residual": -1.}},
])
def test_layered_negative_receipt_never_publishes(tmp_path, value):
    """A rejected first entry creates no registry and a later failure preserves the old one."""
    from NRSS_XRD.qualification import activate_layered_recipe, selected_layered_recipe

    path = tmp_path / "layered.json"

    def decision(scope):
        return dict(decision="promote", baseline="direct", winner="incident_reuse", runtime_scope=scope)

    a, b = "a" * 64, "b" * 64
    with pytest.raises(ValueError, match="layered replay"):
        activate_layered_recipe(path, a, decision(a), lambda _: value)
    assert not path.exists()

    def valid(stage):
        return {"observed_recipe": selected_layered_recipe(stage, a), "errors": {}, "wall_ms": 1.0}

    assert activate_layered_recipe(path, a, decision(a), valid)["observed_recipe"] == "incident_reuse"
    prior = path.read_bytes()
    with pytest.raises(ValueError, match="layered replay"):
        activate_layered_recipe(path, b, decision(b), lambda _: value)
    assert path.read_bytes() == prior
    assert selected_layered_recipe(path, a) == "incident_reuse"
    assert selected_layered_recipe(path, b) == "direct"


def check_compact_domain(backend):
    """A physical 3D repeat needs different finite sums for all four paths."""
    stack = LayerStack(Layer("air"), [index_layer("film", .005+.002j, thickness_nm=240)],
                       index_layer("substrate", .018+.003j))
    crystal = Crystal([[1., .3, -.4], [4.5, 1.7, 2.8], [3.7, -.4, .8]], occupancy=[1., .7, .19])
    first = np.array([[1+1j, -.4j, .32], [-.4j, 2, .1j], [.32, .1j, .6]])
    second = np.array([[.7, .26, -.73j], [.26, 1-.1j, .28], [-.73j, .28, 1.2]])
    response = [first, second, np.eye(3)]
    vectors = [[10, 1.3, -.2], [-.4, 7, 1.5], [2.1, -.7, 8.1]]
    domain = FiniteDomain((3,2,5), vectors, origin_A=[2., -3., -121.])
    regions = [
        ScatteringRegion.from_crystal("film", crystal, response, domain=domain,
                                      origin_A=[0., 2., -274.], rotation=euler_zyz(31, 19, 11)),
        ScatteringRegion.from_crystal("film", crystal, response, domain=domain,
                                      origin_A=[3.4, -7., 1.], rotation=euler_zyz(0, 0, 0)),
    ]
    assert regions[0].motif_size == 3 and regions[0].site_count == 90
    expanded = [ScatteringRegion(g.layer, *g.materialize()[:2], occupancy=g.occupancy) for g in regions]
    kin, rays = scattering_rays()
    rays = np.vstack((rays, [0,1,0]))
    direct = LayeredScattering(stack, 2477.6, kin, rays)
    trial = LayeredScattering(stack, 2477.6, kin, rays, backend=backend, recipe="compact")
    expected = direct.jones(expanded, return_paths=True)
    observed = trial.backend.to_host(trial.jones(regions, return_paths=True))
    np.testing.assert_allclose(observed, expected, rtol=7e-12, atol=3e-12)
    np.testing.assert_allclose(observed, sum(direct.jones_momentum(g) for g in expanded), atol=3e-12)
    assert trial.last_recipe == "compact"
    assert np.isnan(observed[-1]).all()
    # Full coherent fields, followed by independent grains with unequal weights.
    fields = np.array([direct.incoming_basis[0] + 1j * direct.incoming_basis[1]])
    common = dict(weights=[.73, .27], fields=fields, analyzer_basis=[0,1,.3])
    np.testing.assert_allclose(trial.backend.to_host(trial.population(regions, **common)),
                               direct.population(expanded, **common), rtol=3e-11, atol=1e-10)
    invalid = ScatteringRegion.from_crystal("film", crystal, response, domain=domain, origin_A=[0,0,-3000])
    with pytest.raises(ValueError, match="outside layer"):
        trial.jones(invalid)


def test_path_resolved_compact_domain():
    check_compact_domain("numpy")


@pytest.mark.gpu
def test_path_resolved_compact_domain_cuda():
    check_compact_domain("cupy")


def test_compact_domain_scaling_and_exact_bragg():
    stack = LayerStack(Layer("air"), [index_layer("film", 0j, thickness_nm=30)], Layer("vacuum"))
    beam = Beam.grazing(1.4, "p")
    ray = [beam.k_in * [1.,1.,-1.]]
    crystal = Crystal([[0.,0.,0.]])
    region = ScatteringRegion.from_crystal(
        "film", crystal, [1.+.2j], origin_A=[0.,0.,-100.],
        domain=FiniteDomain([10**9,3,1], np.diag([6.1,7.4,8.2])),
    )
    motif = ScatteringRegion("film", [[0.,0.,-100.]], [1.+.2j])
    assert region.site_count == 3*10**9 and region.motif_size == 1
    with pytest.raises(MemoryError, match="materialization"):
        region.materialize()
    trial = LayeredScattering(stack, 2477.6, beam.k_in, ray, recipe="compact")
    np.testing.assert_allclose(trial.jones(region), 3e9 * trial.jones(motif), rtol=2e-13)


def test_compact_staged_replay_runs_public_jones(tmp_path):
    from time import perf_counter
    from NRSS_XRD.qualification import activate_layered_recipe, restore_layered_recipe

    stack = LayerStack(Layer("air"), [index_layer("film",4e-5+2e-6j,thickness_nm=100)], Layer("back"))
    kin, rays = scattering_rays()
    region = ScatteringRegion.from_crystal(
        "film", Crystal([[0.,0.,1.],[2.,-.3,2.]]), [1.+.2j,-.9],
        domain=FiniteDomain([6,2,1], np.diag([6.1,7.4,8.2])), origin_A=[2.,0.,-400.],
    )
    registry = tmp_path / "local.json"
    p = LayeredScattering(stack,2477.6,kin,rays)
    reference = p.jones(region,return_paths=True)
    scope = p.jones_recipe_scope(region,return_paths=True)
    decision = dict(decision="promote",winner="compact",baseline="incident_reuse",runtime_scope=scope)

    def replay(stage):
        solver = LayeredScattering(stack,2477.6,kin,rays,recipe="auto",recipe_registry=stage)
        start = perf_counter()
        y = solver.jones(region,return_paths=True)
        np.testing.assert_allclose(y,reference,rtol=3e-12,atol=3e-12)
        return dict(observed_recipe=solver.last_recipe,wall_ms=1e3*(perf_counter()-start),
                    errors={"paths":float(np.max(abs(y-reference))/np.max(abs(reference)))})

    with pytest.raises(ValueError,match="numerical evidence"):
        activate_layered_recipe(registry,scope,decision,lambda _: "compact")
    assert not registry.exists()
    assert activate_layered_recipe(registry,scope,decision,replay)["observed_recipe"] == "compact"
    p.recipe, p.recipe_registry = "auto", registry
    p.jones(region)
    assert p.last_recipe == "direct"
    assert replay(registry)["observed_recipe"] == "compact"
    restore_layered_recipe(registry,scope)
    assert replay(registry)["observed_recipe"] == "direct"
