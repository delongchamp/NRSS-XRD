"""Physical angular measure compared with a separately clipped planar rule."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

from NRSS_XRD import Beam, DetectorPanel, Layer, LayerStack, RadialAperture, ScatteringRegion, layered_pixel_integral
from NRSS_XRD.conventions import wavelength_A


@pytest.mark.parametrize("pitch", [.172, .075])
def test_radial_window_matches_planar_constant_and_gradient(pitch):
    beam = Beam.grazing(1.6, "s")
    energy, d, z0 = 2477.6, 145., .12*pitch
    panel = DetectorPanel((1, 3), [d, 0., z0], [pitch, pitch], u_hat=[0, 1, 0], v_hat=[0, 0, 1],
                          mask=np.array([[True, False, False]]))
    k = 2*np.pi/wavelength_A(energy)
    upper = k*np.linalg.norm(np.array([d, 0., .25*pitch])/np.hypot(d, .25*pitch)-beam.k_in)
    aperture = RadialAperture((0., upper))
    g = aperture.prepare(panel, beam, energy)
    assert not g.accepted_solid_angle_sr[0, 0]
    assert 0. < g.accepted_fraction[0, 1] < 1.
    assert aperture.prepare(panel, beam, energy) is g
    aperture.release()
    assert aperture.prepare(panel, beam, energy) is not g
    rays, mass = g._boundary[0, 1].quadrature(13)

    def independent(f):
        def along_u(y):
            def q(z):
                v = np.array([d, y, z])
                return k*np.linalg.norm(v/np.linalg.norm(v)-beam.k_in)
            z = brentq(lambda z: q(z)-upper, 0., pitch)
            def weighted(t):
                v = np.array([d, y, t])
                r = np.linalg.norm(v)
                return f(v/r)*d/r**3
            return quad(weighted, 0., z, epsabs=1e-19)[0]
        return quad(along_u, -pitch/2, pitch/2, epsabs=1e-19)[0]

    np.testing.assert_allclose(g.accepted_solid_angle_sr[0, 1], independent(lambda ray: 1.), rtol=5e-10)
    np.testing.assert_allclose(mass @ (1+rays[:, 2]), independent(lambda ray: 1+ray[2]), rtol=5e-10)
    stack = LayerStack(Layer("vacuum"), [], Layer("back"))
    site = ScatteringRegion("back", [[0., 0., -2.]], [1.])
    value = layered_pixel_integral(stack, [energy], beam, panel, [site], propagation="born", aperture=aperture)
    np.testing.assert_allclose(value.I_pixel_solid_angle[0, 0, 1, 0],
                               independent(lambda ray: 1-ray[1]**2), rtol=5e-10)
