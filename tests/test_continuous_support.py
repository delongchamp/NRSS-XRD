"""Independent tilt moments, local extinction and prepared support invalidation."""

import numpy as np
import pytest
from scipy.integrate import quad

from NRSS_XRD import Beam, Layer, LayeredPowder, LayerStack, OOPConvergence, OOPConvergenceError, ScatteringRegion
from NRSS_XRD.conventions import wavelength_A


def physical(backend, separation=942.2835374797038, angle=0.):
    beam = Beam.grazing(1.6, "s")
    stack = LayerStack(Layer("air"), [Layer("film", thickness_nm=100.)], Layer("back"))
    ray = beam.k_in * [1., 1., -1.]
    axis = np.cos(angle)*beam.polarization.real + np.sin(angle)*np.cross(ray, beam.polarization.real)
    positions = [[0., 0., separation/2], [0., 0., -separation/2]] if separation else [[0., 0., 0.]]
    strengths = np.ones(len(positions)) if separation else [3.25]
    sites = ScatteringRegion("film", positions, strengths, origin_A=(0., 0., -500.))
    request = LayeredPowder(stack, [2477.6], beam, [ray], sites, analyzer_basis=axis, backend=backend)
    return request, dict(fields=beam.polarization)


def scalar_reference(sigma, separation, cap=48.):
    width = np.deg2rad(sigma)
    x_max = min(cap/sigma, 14.)
    q = 4*np.pi/wavelength_A(2477.6)*np.sin(np.deg2rad(1.6))
    def density(x):
        return np.sin(width*x)/width * np.exp(-x*x/2)
    def integrand(x):
        return density(x)*4*np.cos(q*separation*np.cos(width*x)/2)**2
    return quad(integrand, 0., x_max, epsrel=1e-12, epsabs=1e-15)[0]/quad(density, 0., x_max)[0]


def support_trials(backend):
    d = 942.2835374797038
    request, field = physical(backend, d, .23)
    convergence = OOPConvergence(48., orders=(48, 8, 9), gamma_shift=.239, spin_shift=.419)
    broad = np.array([[16., .14, .11], [16., -.14, .11]])
    narrow = np.array([[.1, .14, .11], [.05, .14, .11], [.5, -.21, .37], [.1, .14, .11]])
    prep = request.prepare_continuous(convergence, **field)
    power = np.array([np.cos(.23)**2, np.sin(.23)**2])
    for i, values in enumerate((broad, narrow, broad[::-1])):
        trial = prep.run(values, recipe="oop_power")
        baseline = prep.run(values, recipe="oop_fixed_retained")
        np.testing.assert_allclose(trial.power, baseline.power, rtol=1e-12, atol=1e-15)
        assert trial.diagnostics["angular_support_rebuilt"] is bool(i)
        expected = np.array([scalar_reference(width, d) for width, _, _ in values])
        np.testing.assert_allclose(trial.power[:, 0, 0, :, 0], expected[:, None]*power, rtol=1e-9, atol=1e-13)
        assert len(trial.diagnostics["angular_moments"]["reference"]) == len(values)

    for separation in (d*.998, d*1.002):
        perturbed, incident = physical(backend, separation)
        value = perturbed.run_continuous(convergence, narrow, recipe="oop_nested", **incident)
        expected = np.array([scalar_reference(width, separation) for width, _, _ in narrow])
        np.testing.assert_allclose(value.power.sum(axis=(-2, -1)).ravel(), expected, rtol=1e-9, atol=1e-13)
    with pytest.raises(OOPConvergenceError, match="row 0"):
        request.run_continuous(OOPConvergence(48., orders=(2, 3, 3)), narrow, **field)


def extinction_trials(backend):
    convergence = OOPConvergence(48., orders=(16, 8, 9))
    for angle in (0., 1e-5, 1e-3):
        request, field = physical(backend, 0., angle)
        observed = request.prepare_continuous(convergence).run([[16., .2, .3]], recipe="oop_gram", **field)
        expected = 3.25**2 * np.array([np.cos(angle)**2, np.sin(angle)**2])
        np.testing.assert_allclose(observed.power.ravel(), expected, rtol=1e-8, atol=1e-24)


def test_local_extinction_rejects_a_resolvable_weak_error():
    from NRSS_XRD.oop import OOPResult, _check_angular

    bright = np.array([1., 0.]).reshape(1, 1, 1, 2, 1)
    nominal = OOPResult(bright, {})
    below_roundoff = bright.copy()
    below_roundoff[..., 1, 0] = 1e-33
    assert _check_angular([("reference", nominal), ("spin", OOPResult(below_roundoff, {}))], 1e-9) == {"spin": 0.}
    weak = bright.copy()
    weak[..., 1, 0] = 1e-10
    changed = weak.copy()
    changed[..., 1, 0] *= 4
    with pytest.raises(OOPConvergenceError, match="analyzer 1"):
        _check_angular([("reference", OOPResult(weak, {})), ("spin", OOPResult(changed, {}))], 1e-9)


def test_continuous_support_cpu():
    support_trials("numpy")
    extinction_trials("numpy")


@pytest.mark.gpu
def test_continuous_support_cuda():
    support_trials("cupy")
    extinction_trials("cupy")
