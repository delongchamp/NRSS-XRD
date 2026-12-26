"""Hand-computed node weights, coherent depth attenuation and detector halo."""

import numpy as np
import pytest
import xarray as xr

from NRSS_XRD import (
    Beam, DetectorPanel, DetectorResponse, EnergySchedule, IlluminationSchedule, Layer, LayeredScattering, LayerStack,
    OpticalConstants, ScatteringRegion, prepare_layered_scan, read_netcdf, reduce_scan_peak,
)
from NRSS_XRD.conventions import wavelength_A
from NRSS_XRD.optics import atomic_f0
from NRSS_XRD.qualification import stable_digest
from NRSS_XRD.qualified_recipes import stage_qualified_recipes
from NRSS_XRD.results import write_netcdf


def _case(absorbing=False, elastic=False):
    states = Beam.grazing(1.2, "s")
    beam = Beam(states.k_in, fields=[states.polarization, np.cross(states.k_in, states.polarization)])
    illumination = IlluminationSchedule(
        beam, EnergySchedule([2476., 2477.6, 2476.], offset_eV=.1),
        angular_offsets_rad=np.deg2rad([[-.4, 0], [.4, 0]]), angular_zero=[0., 0., -1.],
        weights=[.25, .75], joint_energy_offsets_eV=[-.2, .4],
    )
    panel = DetectorPanel((1, 3), (145., 0., .04), (.172, .172), u_hat=(0, 1, 0), v_hat=(0, 0, 1),
                          mask=np.array([[True, False, False]]))
    n = 1. - (2e-5 if absorbing else 0.) + (2e-6j if absorbing else 0j)
    optic = OpticalConstants(None, n*n-1, scope="bulk", quantity="susceptibility")
    stack = LayerStack(Layer("air"), [Layer("film", optic, thickness_nm=100.)], Layer("substrate"))
    positions = np.array([[0., .3, -40.], [.07, 2.0, -120.]])
    first_model = dict(elastic_terms={"S": [1.5]}, elastic_reference_Ainv=.01) if elastic else {}
    second_model = dict(elastic_terms={"C": [-.8]}, elastic_reference_Ainv=.04) if elastic else {}
    first = ScatteringRegion("film", positions[:1], [1.25-.2j], **first_model)
    second = ScatteringRegion("film", positions[1:], [.72+.38j], **second_model)
    dose = dict(exposure_s=[3., 5., 3.], sample_length_mm=1., beam_height_mm=.03, photon_flux_hz=40.,
                absorption_fraction=[[.2, .1], [.3, .5], [.2, .1]])
    return illumination, panel, stack, [(first, second)], dose, n


def _integrate(illumination, groups, scan, node, n, order=60):
    # Direct rectangular integration after independently clipping the horizon.
    x, w = np.polynomial.legendre.leggauss(order)
    y = -.172 + .086*x[:, None] + np.zeros((1, order))
    z = .126*(x[None, :] + 1)/2 + np.zeros((order, 1))
    positions = np.stack([np.full_like(y, 145.), y, z], axis=-1).reshape(-1, 3)
    distances = np.linalg.norm(positions, axis=-1)
    rays = positions / distances[:, None]
    measure = (.086*.126/2) * (w[:, None]*w).ravel() * 145. / distances**3
    beam = illumination.beam_at(scan, node)
    k = 2*np.pi/wavelength_A(illumination.nodes_eV[scan, node])
    q = k * (rays - beam.k_in)
    depth = -np.concatenate([region.positions_A for region in groups[0]])[:, 2]
    attenuation = (k*n.imag) * (1/-beam.k_in[2] + 1/rays[:, 2])
    transfer = np.linalg.norm(q, axis=1)
    factors = np.column_stack([
        1.25-.2j + 1.5*(atomic_f0("S", transfer)-atomic_f0("S", .01)),
        .72+.38j - .8*(atomic_f0("C", transfer)-atomic_f0("C", .04)),
    ])
    amplitude = np.sum(np.exp(-1j*q @ np.concatenate([region.positions_A for region in groups[0]]).T
                              - attenuation[:, None]*depth)*factors, axis=1)
    s = np.array([0., 1., 0.]) - rays[:, 1, None]*rays
    s /= np.linalg.norm(s, axis=1, keepdims=True)
    p = np.cross(rays, s)
    # An analyzer's sign convention does not affect the individual powers.
    projected = np.stack((s, p), axis=1) @ beam.fields([0.]).T
    return np.einsum("r,rae->ae", measure, abs(projected * amplitude[:, None, None])**2)


def _check_instrument(backend, tmp_path):
    for branch in ("born", "straight", "dwba"):
        illumination, panel, stack, groups, dose, n = _case(absorbing=branch == "straight", elastic=True)
        fluorescence = xr.DataArray([[.001, 0., 0.]], dims=("v", "u"))
        efficiency = xr.DataArray([[.90, .60, .35], [.35, .80, .60]], dims=("node", "u"))
        response = DetectorResponse(fluorescence=fluorescence, psf=[[0., 0., .8]], efficiency=efficiency,
                                    throughput=.73, readout_background=3., counts_per_photon_electron2_sr=7.)
        kwargs = dict(propagation=branch, detector_response=response, dose_options=dose, pixel_integral=True,
                      analyzer_basis=[0., 1., 0.])
        plan = prepare_layered_scan(stack, illumination, panel, groups, roi=np.array([[False, True, False]]), **kwargs)
        result = plan.run(backend=backend, max_order=33, rtol=2e-6)
        full = prepare_layered_scan(stack, illumination, panel, groups, **kwargs).run(backend=backend, rtol=2e-6)
        np.testing.assert_allclose(result.I_detector.isel(u=1), full.I_detector.isel(u=1), rtol=1e-11)
        assert int(plan.preflight.expected_computed_pixels.max()) == 1
        assert not result.node_valid.any() and result.node_readout_valid.isel(u=1).all()
        assert result.node_computed.isel(u=0).all() and not result.node_computed.isel(u=2).any()
        expected = np.full((3, 2, 2), 3.)
        for scan in range(3):
            for node in range(2):
                physical = _integrate(illumination, groups, scan, node, n)
                np.testing.assert_allclose(
                    result.I_node_analyzed_integral_computed.values[scan, node, 0, 0], physical,
                    rtol=2e-6, atol=5e-13,
                )
                beam = illumination.beam_at(scan, node)
                intercept = min(1, -beam.k_in[2]/.03)*40.*dose["exposure_s"][scan]*illumination.weights[scan, node]
                assert result.intercepted_weight.values[scan, node] == pytest.approx(intercept)
                expected[scan] += (physical+.001)*.8*efficiency.values[node, 1]*.73*intercept*7.
        np.testing.assert_allclose(result.I_detector.values[:, 0, 1], expected, rtol=1e-10, atol=1e-10)
        np.testing.assert_array_equal(result.I_detector[0], result.I_detector[2])
        path = tmp_path / f"{branch}.nc"
        write_netcdf(result, path)
        xr.testing.assert_identical(read_netcdf(path), result)
        reduced = reduce_scan_peak(result, [.3, .32, .34, .37], scan=0, analyzer=0, incident=0,
                                   fixed_window_Ainv=[.325, .340], predicted_center_Ainv=.33,
                                   moving_half_width_Ainv=.01)
        assert reduced.attrs["measured_units"] == "counts"
        assert np.isfinite(reduced.observed_area.sel(aperture="fixed").item())
        with pytest.raises(ValueError, match="independent-bin"):
            reduce_scan_peak(result, [.3, .32, .34, .37], scan=0, analyzer=0, incident=0, variance=[1., 1., 1.])


def test_scan_detector_halo_node_exposure_and_propagation(tmp_path):
    _check_instrument("numpy", tmp_path)


@pytest.mark.gpu
def test_scan_detector_halo_cuda(tmp_path):
    _check_instrument("cupy", tmp_path)


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_reduced_spectral_and_intercepted_coverage_for_masked_halo(backend, tmp_path):
    illumination, panel, stack, groups, dose, _ = _case()

    def donor(energy):
        if energy > 2476.2:
            raise KeyError("masked high-energy donor")
        return groups

    response = DetectorResponse(psf=[[0., 0., .8]], throughput=0., readout_background=3.)
    options = dict(detector_response=response, dose_options=dose, pixel_integral=True,
                   roi=np.array([[False, True, False]]))
    for propagation in ("born", "straight", "dwba"):
        with pytest.raises(ValueError, match="missing optical donor"):
            prepare_layered_scan(stack, illumination, panel, donor, propagation=propagation, **options)
        plan = prepare_layered_scan(stack, illumination, panel, donor, propagation=propagation,
                                    missing="mask", **options)
        data = plan.run(backend=backend)
        result = reduce_scan_peak(data, [.3, .32, .34, .37], scan=0, analyzer=0, incident=0, v_slice=0)
        intercept = np.minimum(1., np.sin(np.deg2rad([.8, 1.6]))/.03)
        photon_mass = 120*intercept*np.array([.25, .75])
        np.testing.assert_allclose(result.spectral_planned_weight, [0., .8, 0.], rtol=1e-13)
        np.testing.assert_allclose(result.spectral_coverage, [np.nan, .25, np.nan], rtol=1e-13)
        np.testing.assert_allclose(result.exposure_coverage, [np.nan, photon_mass[0]/sum(photon_mass), np.nan])
        np.testing.assert_allclose(result.aperture_spectral_coverage, [.25, .25])
        assert result.spectral_support_status.values.tolist() == ["no planned support", "incomplete", "no planned support"]
        assert result.scan_incomplete_spectrum.item() and result.scan_incomplete_exposure.item()
        np.testing.assert_array_equal(result.node_incomplete_spectrum, [False, True])
        assert result.integrated[1].item() == 3.
        assert data.I_detector_signal.isel(scan=0, v=0, u=1, analyzer=0, incident=0).item() == 0.
        pure = reduce_scan_peak(data, [.3, .32, .34, .37], scan=0, analyzer=0, incident=0,
                                complete_exposure_only=True)
        assert not pure.valid.any() and pure.spectral_coverage[1].item() == .25
        path = tmp_path/f"masked-halo-{propagation}.nc"
        write_netcdf(result, path)
        xr.testing.assert_identical(read_netcdf(path), result)


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_scan_matches_incident_photons_and_absorbed_dose_for_s_and_p(backend):
    illumination, panel, stack, groups, dose, _ = _case(absorbing=True, elastic=True)
    panel = DetectorPanel((1, 2), (145., 0., 1.5), (.172, .172), u_hat=(0, 1, 0), v_hat=(0, 0, 1))
    mass = 2e-9
    absorption = {"s": np.array([.18, .29]), "p": np.array([.31, .51])}
    results = {}
    direct_dose = {}
    for pol in absorption:
        light = IlluminationSchedule(
            Beam.grazing(1.2, pol), EnergySchedule([2476.]),
            angular_offsets_rad=np.deg2rad([[-.4, 0], [.4, 0]]), angular_zero=[0., 0., -1.],
            weights=[.25, .75], joint_energy_offsets_eV=[-.2, .4],
        )
        options = dict(dose, exposure_s=3., absorption_fraction=absorption[pol], irradiated_mass_kg=mass)
        kwargs = dict(detector_response=DetectorResponse(counts_per_photon_electron2_sr=1.),
                      analyzer_basis=[0., 1., 0.], pixel_integral=True)
        incident = prepare_layered_scan(stack, light, panel, groups, dose_options=options, **kwargs)
        result = incident.run(backend=backend)
        count = options["photon_flux_hz"]*options["exposure_s"]
        clipped = np.minimum(1., np.sin(np.deg2rad([.8, 1.6]))/.03)
        expected = count*clipped*light.weights[0]
        np.testing.assert_allclose(result.intercepted_weight.values[0], expected, rtol=1e-12)
        direct_dose[pol] = np.dot(expected*absorption[pol], light.nodes_eV[0])*1.602176634e-19/mass
        assert result.absorbed_dose_Gy.item() == pytest.approx(direct_dose[pol], rel=1e-12, abs=0.)
        results[pol] = result
    np.testing.assert_array_equal(results["s"].incident_weight, results["p"].incident_weight)
    assert direct_dose["p"] > 1.5*direct_dose["s"]
    ratio = direct_dose["s"]/direct_dose["p"]
    matched = prepare_layered_scan(
        stack, light, panel, groups, dose_options=dict(options, exposure_s=3.*ratio), **kwargs,
    ).run(backend=backend)
    assert matched.absorbed_dose_Gy.item() == pytest.approx(direct_dose["s"], rel=1e-12, abs=0.)
    np.testing.assert_allclose(matched.I_detector, results["p"].I_detector*ratio, rtol=1e-12)
    np.testing.assert_array_equal(matched.I_node_analyzed_integral_computed,
                                  results["p"].I_node_analyzed_integral_computed)


def _check_elastic_jones(backend):
    illumination, _, stack, groups, _, _ = _case(absorbing=True, elastic=True)
    beam = illumination.beam_at(0, 0)
    energy = illumination.nodes_eV[0, 0]
    rays = np.array([[1., -.12, .021], [1., .17, .033], [1., 0., .045]])
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    solver = LayeredScattering(stack, energy, beam.k_in, rays, recipe="compact", backend=backend)
    dynamic = solver.backend.to_host(solver.jones(groups[0], return_paths=True))
    expected = []
    for ray, transfer in zip(rays, np.linalg.norm(solver.q_lab_Ainv, axis=1), strict=True):
        response = [1.25-.2j + 1.5*(atomic_f0("S", transfer)-atomic_f0("S", .01)),
                    .72+.38j - .8*(atomic_f0("C", transfer)-atomic_f0("C", .04))]
        plan = LayeredScattering(stack, energy, beam.k_in, ray[None], recipe="direct", backend=backend)
        static = [ScatteringRegion("film", region.positions_A, [factor])
                  for factor, region in zip(response, groups[0], strict=True)]
        expected.append(plan.backend.to_host(plan.jones(static, return_paths=True))[0])
    np.testing.assert_allclose(dynamic, expected, atol=5e-14, rtol=2e-12)
    momentum = sum(solver.backend.to_host(solver.jones_momentum(region)) for region in groups[0])
    np.testing.assert_allclose(dynamic, momentum, atol=5e-14, rtol=2e-12)
    prep = solver.prepare_azimuth(groups[0][0])
    rotated = prep.run([0.], fields=beam.fields([0.])).power
    single = solver.jones(groups[0][0])
    np.testing.assert_allclose(solver.backend.to_host(rotated), solver.backend.to_host(
        solver.intensity(single, fields=beam.fields([0.]))), atol=5e-14, rtol=2e-12)


def test_elastic_jones_reflecting_film():
    _check_elastic_jones("numpy")


@pytest.mark.gpu
def test_elastic_jones_reflecting_film_cuda():
    _check_elastic_jones("cupy")


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_batched_pixel_scan_keeps_support_and_response(backend, tmp_path, monkeypatch):
    illumination, panel, stack, groups, dose, _ = _case(absorbing=True, elastic=True)
    grid = np.arange(-2, 3, dtype=float)
    blur = np.exp(-grid**2/2.)
    blur /= blur.sum()
    kwargs = dict(dose_options=dose, pixel_integral=True, detector_response=DetectorResponse(
        psf=[blur], efficiency=.7, throughput=0., fluorescence=.01, readout_background=5.,
    ))
    options = dict(backend=backend, max_order=33, ray_block=256)
    scan = prepare_layered_scan(stack, illumination, panel, groups, **kwargs)
    expected = scan.run(recipe="compact", **options)
    digest = stable_digest("isolated compact batch test")
    key = scan.pixel_recipe_scope(**options)
    path = stage_qualified_recipes(tmp_path/"staged", {key: "compact_batch"},
                                   plan_digest=digest, evidence_digest=digest)
    monkeypatch.setenv("NRSS_XRD_QUALIFICATION_STAGE", str(path.parent))
    actual = scan.run(recipe="auto", recipe_registry=path, **options)
    assert "compact_batch" in actual.attrs["provenance_json"]
    for key in ("I_node_analyzed_integral_computed", "I_node_before_psf", "I_node_after_psf",
                "I_detector", "node_readout_valid", "node_computed"):
        xr.testing.assert_allclose(actual[key], expected[key], rtol=3e-11, atol=1e-12)
    assert (actual.I_detector.where(actual.detector_active).values[:, 0, 1:] == 5.).all()
    changed = scan.run(recipe="auto", recipe_registry=path, ray_block=255,
                       backend=backend, max_order=33)
    assert "compact_batch" not in changed.attrs["provenance_json"]
    with pytest.raises(ValueError, match="unresolved pixel integral"):
        scan.run(recipe="compact_batch", backend=backend, max_order=3, rtol=0.)
