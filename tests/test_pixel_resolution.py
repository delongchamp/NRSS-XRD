"""Require resolution of a coherent lobe and rejection of insufficient work."""

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import roots_legendre

from NRSS_XRD import Beam, DetectorPanel, EnergySchedule, IlluminationSchedule, Layer, LayerStack
from NRSS_XRD import RadialAperture, ScatteringRegion, layered_pixel_integral, prepare_layered_scan
from NRSS_XRD.conventions import wavelength_A


E = 2477.6
X, Z = 145., 1.21
BEAM = Beam.grazing(1.6, "s")
STACK = LayerStack(Layer("air"), [], Layer("back"))
SITES = np.arange(-120, 121)*2000.
POSITIONS = np.column_stack((np.zeros_like(SITES), SITES, np.full_like(SITES, -20.)))


def panel(pitch_u, pitch_v, center, columns=1):
    return DetectorPanel((1, columns), [X, center, Z], [pitch_u, pitch_v],
                         u_hat=[0, 1, 0], v_hat=[0, 0, 1])


def planar_reference(energy, y_edges, z_edges, weights, radial_edge=None):
    """Integrate a vacuum cosine sum on a plane with independent conic clipping."""
    k = 2*np.pi/wavelength_A(energy)
    lo, hi = z_edges
    z_nodes, z_weights = roots_legendre(16)

    def integrate(order):
        nodes, measure = roots_legendre(order)
        length = (y_edges[1]-y_edges[0])/2
        y = length*nodes+np.mean(y_edges)
        upper = np.full_like(y, hi)
        if radial_edge is not None:
            for i, yy in enumerate(y):
                def residual(zz):
                    ray = np.array((X, yy, zz))
                    return k*np.linalg.norm(ray/np.linalg.norm(ray)-BEAM.k_in)-radial_edge
                if residual(hi) > 0.:
                    upper[i] = lo if residual(lo) >= 0. else brentq(residual, lo, hi, xtol=1e-15)
        half = (upper-lo)/2
        z = lo+(1.+z_nodes[:, None])*half
        r = np.sqrt(X**2+y**2+z**2)
        uy = y/r
        factor = np.cos(k*uy[..., None]*SITES) @ weights
        return float(np.sum(length*half*measure*z_weights[:, None] * (X/r**3)*(1-uy**2)*factor**2))

    coarse, fine = [integrate(n) for n in (256, 384)]
    np.testing.assert_allclose(coarse, fine, rtol=1e-11, atol=2e-18)
    return fine


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_coherent_pixel_pitch_clipping_and_exhaustion(backend):
    pitch = .075
    clip_direction = np.array([X, 0., Z])
    clip_q = 2*np.pi/wavelength_A(E)*np.linalg.norm(clip_direction/np.linalg.norm(clip_direction)-BEAM.k_in)
    aperture = RadialAperture((0., clip_q))
    for sign, width in ((-1, 31000.), (1, 45000.)):
        y0 = sign*.21*pitch
        weights = np.exp(-.5*(SITES/width)**2)
        region = ScatteringRegion("back", POSITIONS, weights)
        detector = panel(pitch, pitch, y0)
        integral = layered_pixel_integral(STACK, [E], BEAM, detector, [region], recipe="compact_batch",
                                          backend=backend, aperture=aperture)
        target = planar_reference(E, y0+pitch*np.array([-.5, .5]), Z+pitch*np.array([-.5, .5]), weights, clip_q)
        assert integral.pixel_resolved.item() and integral.valid.item()
        np.testing.assert_allclose(integral.I_pixel_solid_angle.item(), target, rtol=1e-6, atol=2e-14)
    narrow = ScatteringRegion("back", POSITIONS, np.exp(-.5*(SITES/40000.)**2))
    detector = panel(.172, .172, -.15*.172)
    bad = layered_pixel_integral(STACK, [E], BEAM, detector, [narrow], backend=backend,
                                 recipe="compact_batch", max_order=3)
    assert bad.pixel_active.item() and not bad.pixel_resolved.item() and not bad.valid.item()
    assert np.isnan(bad.I_pixel_solid_angle.item()) and bad.pixel_exhaustion.item()
    light = IlluminationSchedule(BEAM, EnergySchedule([E, E+.1]))
    scan = prepare_layered_scan(STACK, light, detector, [narrow], pixel_integral=True)
    for route in ("auto", "direct", "compact", "compact_batch", "spectral_batch"):
        with pytest.raises(ValueError, match=r"unresolved pixel integral at scan 0, node 0, v/u"):
            scan.run(recipe=route, backend=backend, max_order=3)
    print(backend, "clipped pitch 75 µm matched both independent references", "exhaustion:", bad.pixel_exhaustion.item())


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_coherent_lobe_additivity_and_mixed_resolution(backend):
    pitch = .075
    weights = np.exp(-.5*(SITES/31000.)**2)
    region = ScatteringRegion("back", POSITIONS, weights)
    open_pixel = panel(2*pitch, pitch, .003)
    divided = panel(pitch, pitch, .003, 2)
    args = dict(recipe="compact_batch", backend=backend)
    wide = layered_pixel_integral(STACK, [E], BEAM, open_pixel, [region], **args)
    pieces = layered_pixel_integral(STACK, [E], BEAM, divided, [region], **args)
    target = planar_reference(E, .003+pitch*np.array([-1., 1.]), Z+pitch*np.array([-.5, .5]), weights)
    assert wide.valid.item() and pieces.valid.values.all()
    np.testing.assert_allclose(wide.I_pixel_solid_angle, target, rtol=1e-6, atol=2e-14)
    np.testing.assert_allclose(pieces.I_pixel_solid_angle.sum(), target, rtol=1e-6, atol=2e-14)
    smooth = ScatteringRegion("back", [[0., 0., -20.]], [1.])
    low = layered_pixel_integral(STACK, [E], BEAM, divided, [smooth], max_order=5, **args)
    assert low.valid.values.all()
    print(backend, "split integral", float(pieces.I_pixel_solid_angle.sum()), "quadrature", target,
          "orders", pieces.pixel_order.values.tolist(), "smooth", low.pixel_order.values.tolist())
