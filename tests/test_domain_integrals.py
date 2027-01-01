"""Independent finite-copy and rotated-profile integrals."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from NRSS_XRD import FiniteDomain, PeakProfile
from NRSS_XRD.conventions import rotation


def test_reciprocal_period_fixed_material_and_phase():
    cell = np.array([[17, .7, 2.], [2., 8., .3], [.7, 2., 12.]])
    spacing = np.linalg.norm(cell[:, 0])
    direction = cell[:, 0]/spacing
    period = 2*np.pi/spacing
    q = period*np.array([1.0, 1+1/24, 1.113])[:, None]*direction
    shift = np.array([1., 7., -2.4])
    for copies in (8, 24, 96, 192):
        domain = FiniteDomain((copies, 1, 1), cell, origin_A=shift)
        sites = shift + np.arange(copies)[:, None]*cell[:, 0]
        np.testing.assert_allclose(domain.amplitude(q), np.exp(-1j*q @ sites.T).sum(axis=1), atol=3e-11)
        assert abs(domain.amplitude(q[:1])[0])**2 == pytest.approx(copies**2, abs=1e-10)
        for count, offset in ((512, .719), (773, .315)):
            nodes = period*(.5+(np.arange(count)+offset)/count)
            area = period*np.mean(abs(domain.amplitude(nodes[:, None]*direction))**2)
            assert area == pytest.approx(copies*period, rel=1e-12)
            assert (384/copies)*area == pytest.approx(384*period, rel=1e-12)
    nodes = period*(.5+(np.arange(64)+.5)/64)
    coarse = period*np.mean(abs(domain.amplitude(nodes[:, None]*direction))**2)
    assert abs(coarse/(192*period)-1) > .5


@pytest.mark.parametrize("fraction", [0., .39, 1.])
def test_rotated_anisotropic_lab_boxes(fraction):
    widths = np.array([.33, .72, 1.1])
    angle = np.deg2rad(32.)
    R = rotation([0, 0, 1], 32.)
    profile = PeakProfile(widths, rotation=R, lorentzian_fraction=fraction)
    x, y, z = [[-.3, 0., .49], [-.4, .31], [-.21, .88]]
    coarse = profile.lab_bin_mass(x, y, z)
    fine = profile.lab_bin_mass(x, y, z, atol=5e-13, rtol=3e-10)
    total = profile.lab_bin_mass(x[::2], y, z)[0, 0, 0]
    assert total == pytest.approx(coarse.sum(), abs=1e-10)
    np.testing.assert_allclose(coarse, fine, atol=1e-10, rtol=0.)
    c, s = np.cos(angle), np.sin(angle)
    for i, (a, b) in enumerate(zip(x[:-1], x[1:], strict=True)):
        reference = 0.
        for mix, scale, cdf, pdf in (
            (1-fraction, widths/np.sqrt(8*np.log(2)), ndtr, lambda u: np.exp(-u*u/2)/np.sqrt(2*np.pi)),
            (fraction, widths/2, lambda u: .5+np.arctan(u)/np.pi, lambda u: 1/(np.pi*(1+u*u))),
        ):
            def conditional(u):
                lo = max((c*u-b)/s, (y[0]-s*u)/c)
                hi = min((c*u-a)/s, (y[1]-s*u)/c)
                return pdf(u/scale[0])/scale[0]*max(0., cdf(hi/scale[1])-cdf(lo/scale[1]))
            bounds = np.array([c*x0+s*y0 for x0 in (a, b) for y0 in y])
            plane = quad(conditional, bounds.min(), bounds.max(), points=np.sort(bounds)[1:-1], epsabs=1e-13)[0]
            reference += mix*plane*(cdf(z[1]/scale[2])-cdf(z[0]/scale[2]))
        assert fine[i, 0, 0] == pytest.approx(reference, abs=1e-10)


def test_narrow_rotated_gaussian_center_edge_and_clipped_tails():
    width = 1e-7
    profile = PeakProfile([width]*3, rotation=rotation([1, 2, -1], 52.))
    edges = [0., .87*width]
    other = [-.55*width, .8*width]
    mass = profile.lab_bin_mass([-edges[1], 0., edges[1]], other, other)
    sigma = width/np.sqrt(8*np.log(2))
    analytic = (ndtr(edges[1]/sigma)-.5)*(ndtr(other[1]/sigma)-ndtr(other[0]/sigma))**2
    np.testing.assert_allclose(mass[:, 0, 0], analytic, atol=5e-12)
    assert mass.sum() < 1.


@pytest.mark.parametrize("reflection", [-1, 1])
def test_oblique_weak_wing_gaussian_conserves_mass_in_each_axis(reflection):
    # For this y rotation the y marginal is independent. Integrate its
    # clipped mass and the exact conditional z CDF over laboratory x.
    pose = rotation([0, 1, 0], 43.)
    sigma = np.array([.010, .007, .0006])
    x = np.sort(reflection * np.array([.024, .026, .028, .029]))
    y = np.array([-.013, .002, .011])
    z = np.sort(reflection * np.array([-.034, -.023, -.015]))
    peak = PeakProfile(sigma*np.sqrt(8*np.log(2)), rotation=pose)
    xx, zz = (pose*sigma)[[0, 2]]
    std_x = np.linalg.norm(xx)
    slope = xx @ zz / std_x**2
    std_z = sigma[0]*sigma[2]/std_x
    expected = []
    for lo, hi in zip(x[:-1], x[1:], strict=True):
        def marginal(value):
            z_mass = ndtr((z[-1]-slope*value)/std_z)-ndtr((z[0]-slope*value)/std_z)
            return z_mass*np.exp(-.5*(value/std_x)**2)/(std_x*np.sqrt(2*np.pi))

        expected.append(quad(marginal, lo, hi, epsabs=1e-15)[0]*np.diff(ndtr(y[[0,-1]]/sigma[1]))[0])
    measured = peak.lab_bin_mass(x, y, z)
    np.testing.assert_allclose(measured.sum(axis=(1, 2)), expected, atol=2e-12, rtol=2e-8)
    whole = peak.lab_bin_mass(x[[0,-1]], y[[0,-1]], z[[0,-1]]).item()
    assert measured.sum() == pytest.approx(whole, abs=2e-12)


def test_lab_bin_cap_names_unresolved_bin():
    profile = PeakProfile([.1, .2, .3], rotation=rotation([1, 2, 3], 42.))
    with pytest.raises(RuntimeError, match=r"reciprocal bin \(0, 0, 0\).*subdivision limit"):
        profile.lab_bin_mass([-.5, .5], [-.5, .12], [-.5, .5], max_subdivisions=10)
