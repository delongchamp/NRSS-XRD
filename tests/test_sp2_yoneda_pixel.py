"""Yoneda pixel regression for NRSS-XRD 0.1.0a6 (49e7877).

Run with python -m pytest -q -s test_yoneda_pixel.py
Set NRSS_REVIEW_BACKEND=cupy for a separate run on a CUDA host.
The constructed weakly absorbing interface places the lossless critical
line 0.2% of one pitch inside the upper edge at y=0. All 20 NumPy cases
are intended to detect false convergence on a6. No experimental optical
constants are assumed. Detector lengths are in mm, energies in eV.
"""
import numpy as np
import pytest
from scipy.special import roots_legendre
from NRSS_XRD import (
    Beam, DetectorPanel, EnergySchedule, IlluminationSchedule, Layer, LayerStack,
    OpticalConstants, ScatteringRegion, layered_pixel_integral, prepare_layered_scan,
)

ENERGY, X, Z = 2477.6, 145., 1.21
BEAM = Beam.grazing(1.6, "s")
RTOL, ATOL = 1e-6, 1e-14


@pytest.fixture(params=['numpy', pytest.param('cupy', marks=pytest.mark.gpu)])
def backend(request):
    return request.param


def fixture(pitch, beta, edge=.498):
    critical_z = Z + edge*pitch
    n = X / np.hypot(X, critical_z)
    optical = OpticalConstants(None, 1-n + 1j*beta, scope="bulk", quantity="index_decrement")
    stack = LayerStack(Layer("air"), [], Layer("back", optical))
    panel = DetectorPanel((1, 1), [X, 0, Z], [pitch, pitch], u_hat=[0, 1, 0], v_hat=[0, 0, 1])
    members = [ScatteringRegion("back", [[0., 0., 0.]], [1.])]
    return stack, panel, members, n


def fresnel(pitch, n, beta, order):
    """Independent s→s integral in electron² sr for a unit scalar at the interface."""
    # n + i*beta is the substrate index. Reciprocal s fields project onto
    # the incident y direction with cos(phi)=X/rho. No depth phase enters.
    def ts2(s):
        return abs(2*s / (s + np.sqrt(s*s + ((n+1j*beta)**2 - 1))))**2

    x, w = roots_legendre(order)
    y = x[:, None] * (pitch/2)
    rho = np.hypot(X, y)
    zc = rho * np.sqrt(1-n*n) / n
    zc = np.clip(zc, Z-pitch/2, Z+pitch/2)
    # Integrate both sides of the lossless critical contour, using a
    # square mapping to resolve the cusp or its weak-loss continuation.
    t = (x+1)/2
    total = 0.
    for edge in (Z-pitch/2, Z+pitch/2):
        z = zc + (edge-zc)*t*t
        jacobian = abs(edge-zc)*2*t
        r = np.hypot(rho, z)
        density = ts2(np.sin(np.deg2rad(1.6))) * ts2(z/r) * (X/rho)**2
        total += np.sum(density * (X/r**3) * jacobian * (w[:, None]*pitch/2) * (w/2))
    return float(total)


@pytest.mark.parametrize("pitch", [.172, .075])
@pytest.mark.parametrize("beta", [0., 1e-10])
@pytest.mark.parametrize("route", ["direct", "compact", "compact_batch", "auto", "spectral_batch"])
def test_critical_angle_crosses_pixel_edge(pitch, beta, route, backend):
    stack, panel, members, n = fixture(pitch, beta)
    expected = fresnel(pitch, n, beta, 256)
    np.testing.assert_allclose(expected, fresnel(pitch, n, beta, 128), rtol=1e-11, atol=1e-19)
    kwargs = dict(recipe=route, rtol=RTOL, max_order=33, backend=backend)
    if route == "spectral_batch":
        light = IlluminationSchedule(BEAM, EnergySchedule([ENERGY]))
        scan = prepare_layered_scan(stack, light, panel, members, pixel_integral=True,
                                    analyzer_transmission=(1., 0.))
        result = scan.run(**kwargs)
        actual = result.I_integral.item()
        order = "scan"
    else:
        result = layered_pixel_integral(stack, [ENERGY], BEAM, panel, members,
                                        analyzer_weights=(1., 0.), atol_electron2_sr=ATOL, **kwargs)
        assert result.pixel_resolved.item() and result.valid.item()
        actual = result.I_pixel_solid_angle.item()
        order = result.pixel_order.item()
    print(backend, route, pitch, beta, order, actual, expected, abs(actual/expected-1))
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("pitch", [.172, .075])
@pytest.mark.parametrize("beta", [0., 1e-10, 1e-9, 1e-8, 1e-7, 1e-6])
def test_loss_and_contour_motion(pitch, beta, backend):
    for edge in (-.503, -.498, .14, .503):
        stack, panel, members, n = fixture(pitch, beta, edge)
        expected = fresnel(pitch, n, beta, 256)
        np.testing.assert_allclose(expected, fresnel(pitch, n, beta, 128), rtol=1e-10, atol=1e-19)
        result = layered_pixel_integral(
            stack, [ENERGY], BEAM, panel, members, analyzer_weights=(1., 0.),
            atol_electron2_sr=ATOL, recipe="compact", rtol=RTOL, max_order=45, backend=backend,
        )
        assert result.pixel_resolved.item() and result.valid.item()
        np.testing.assert_allclose(result.I_pixel_solid_angle.item(), expected, rtol=RTOL, atol=ATOL)
