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


@pytest.mark.parametrize("pitch", [.172,.075])
def test_tilted_panel_and_prepared_pixel_history(pitch, backend):
    stack, _, regions, n = fixture(pitch, 1e-10, .44)
    angle = .29
    cu, su = np.cos(angle), np.sin(angle)
    panel = DetectorPanel((1,3), [X,.31,Z], [pitch,pitch], u_hat=[0,cu,su], v_hat=[0,-su,cu])
    chi = (1-n*n)/(n*n)
    x, w = roots_legendre(211)
    t = (1+x)/2

    def transmission(s):
        return abs(2*s/(s+np.sqrt(s*s+(n+1e-10j)**2-1)))**2

    expected = np.zeros(3)
    for j,center in enumerate((-pitch,0.,pitch)):
        y0 = .31+cu*(center+pitch/2*x[:,None])
        z0 = Z+su*(center+pitch/2*x[:,None])
        a = cu*cu-chi*su*su
        b = 2*(z0*cu+chi*y0*su)
        c = z0*z0-chi*(X*X+y0*y0)
        crossing = np.clip(-2*c/(b+np.sqrt(b*b-4*a*c)),-pitch/2,pitch/2)
        for edge in (-pitch/2,pitch/2):
            v = crossing+(edge-crossing)*t*t
            y, z = y0-su*v, z0+cu*v
            radius = np.sqrt(X*X+y*y+z*z)
            surface = X/radius**3*(2*t*abs(edge-crossing))*(w[:,None]*pitch/2)*(w/2)
            expected[j] += np.sum(surface*transmission(z/radius)*(X/np.hypot(X,y))**2)
    expected *= transmission(-BEAM.k_in[2])
    light = IlluminationSchedule(BEAM,EnergySchedule([ENERGY,ENERGY]))
    scan = prepare_layered_scan(stack,light,panel,regions,pixel_integral=True,analyzer_transmission=(1.,0.))
    for recipe in ("direct","compact","compact_batch"):
        result = scan.run(backend=backend,recipe=recipe,rtol=RTOL,max_order=45)
        observed = result.I_integral.values.reshape(2,3)
        np.testing.assert_array_equal(observed[0],observed[1])
        np.testing.assert_allclose(observed[0],expected,rtol=RTOL,atol=ATOL)
    limited = layered_pixel_integral(stack,[ENERGY],BEAM,panel,regions,backend=backend,
                                     max_order=3,rtol=1e-14,atol_electron2_sr=0.)
    assert limited.pixel_active.values.all() and not limited.pixel_resolved.values.any()
    assert not limited.valid.values.any() and np.isnan(limited.I_pixel_solid_angle.values).all()
    with pytest.raises(ValueError,match="unresolved"):
        scan.run(backend=backend,recipe="compact",max_order=3,rtol=1e-14)
