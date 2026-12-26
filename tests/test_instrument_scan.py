"""Hand-computed node weights, coherent depth attenuation and detector halo."""

import numpy as np
import pytest
import xarray as xr

from NRSS_XRD import (
    Beam, DetectorPanel, DetectorResponse, EnergySchedule, IlluminationSchedule, Layer, LayerStack,
    OpticalConstants, ScatteringRegion, prepare_layered_scan, read_netcdf, reduce_scan_peak,
)
from NRSS_XRD.conventions import wavelength_A
from NRSS_XRD.results import write_netcdf


def _case(absorbing=False):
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
    first = ScatteringRegion("film", positions[:1], [1.25-.2j])
    second = ScatteringRegion("film", positions[1:], [.72+.38j])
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
    amplitude = np.exp(-1j*q @ np.concatenate([region.positions_A for region in groups[0]]).T
                       - attenuation[:, None]*depth) @ np.array([1.25-.2j, .72+.38j])
    s = np.array([0., 1., 0.]) - rays[:, 1, None]*rays
    s /= np.linalg.norm(s, axis=1, keepdims=True)
    p = np.cross(rays, s)
    # An analyzer's sign convention does not affect the individual powers.
    projected = np.stack((s, p), axis=1) @ beam.fields([0.]).T
    return np.einsum("r,rae->ae", measure, abs(projected * amplitude[:, None, None])**2)


def _check_instrument(backend, tmp_path):
    for branch in ("born", "straight", "dwba"):
        illumination, panel, stack, groups, dose, n = _case(absorbing=branch == "straight")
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
