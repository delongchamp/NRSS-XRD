"""Deliberate continuous-spin alias at an ordinary molecular-domain length.

The separation was chosen by equating the 65-point spin sum to the shifted
73-point sum. Those two values agree with each other away from the exact
continuous answer. The small-budget case must resolve or explicitly refuse.
"""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import j0

from NRSS_XRD import (
    Beam, Layer, LayeredPowder, LayerStack, OOPConvergence, OOPConvergenceError, ScatteringRegion,
)
from NRSS_XRD.conventions import wavelength_A


@pytest.fixture(params=["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def backend(request):
    return request.param


SIGMA_DEG = 0.1
ENERGY_EV = 2477.6


def spin_reference(q, distance):
    """Physical two-site power integrated analytically over continuous spin.

    At a pole (beta, gamma), the local separation has lab z component
    d*u, u = sin(beta) cos(gamma). Its transverse length is d*sqrt(1-u²).
    Spin-averaging the two-site interference cosine gives the J0 factor.
    Integrate the Gaussian tilt per steradian in x = beta / sigma and
    integrate the uniform pole azimuth independently of the solver.
    """
    sigma = np.deg2rad(SIGMA_DEG)
    qxy = np.linalg.norm(q[:2])

    def density(x):
        return np.sin(sigma*x)/sigma * np.exp(-0.5*x*x)

    def weighted_interference(x):
        def angular(gamma):
            u = np.sin(sigma*x)*np.cos(gamma)
            return np.cos(q[2]*distance*u) * j0(qxy*distance*np.sqrt(1-u*u))
        avg = quad(angular, 0., 2*np.pi, epsabs=1e-13, epsrel=1e-12)[0]/(2*np.pi)
        return density(x) * avg

    # Beyond 12 sigma the remaining relative mass is below 6e-32.
    total = quad(density, 0., 12., epsabs=1e-13, epsrel=1e-12)[0]
    integral = quad(weighted_interference, 0., 12., epsabs=1e-13, epsrel=1e-12)[0]
    return 2. + 2.*integral/total


# The forward case shares the AC (020) central ray only. Both samples
# contain two scalar sites in a matched medium. Neither is a P3HT model.
@pytest.mark.parametrize("angle_deg,distance,answer", [
    (None, 115.48420836321856, 2.0934614572441292),
    (80.90090098499618, 139.612769046334, 1.92576671971636),
], ids=["backscatter", "forward"])
@pytest.mark.parametrize("spins", [65, 385], ids=["default", "resolved"])
def test_no_silent_spin_alias(spins, angle_deg, distance, answer, backend):
    beam = Beam.grazing(1.6, "s")
    ray = -beam.k_in
    if angle_deg is not None:
        angle = np.deg2rad(angle_deg)
        ray = np.array([np.cos(angle), 0., np.sin(angle)])
    q = 2*np.pi/wavelength_A(ENERGY_EV) * (ray - beam.k_in)
    expected = spin_reference(q, distance)
    np.testing.assert_allclose(expected, answer, rtol=1e-12, atol=0.)
    stack = LayerStack(Layer("air"), [Layer("film", thickness_nm=100.)], Layer("back"))
    sites = ScatteringRegion(
        "film", [[-distance/2, 0., 0.], [distance/2, 0., 0.]], [1., 1.], origin_A=(0., 0., -500.),
    )
    sample = LayeredPowder(stack, [ENERGY_EV], beam, [ray], sites, backend=backend, pole_block=8)
    conv = OOPConvergence(48., orders=(16, 32, spins))
    try:
        result = sample.run_continuous(conv, [[SIGMA_DEG, 0., 0.]], fields=beam.polarization)
    except OOPConvergenceError:
        if spins == 65:
            return
        raise
    print(angle_deg, distance, spins, float(result.power.sum()), expected,
          result.diagnostics.get("angular_residuals"))
    np.testing.assert_allclose(
        result.power.ravel(), [expected, 0.], rtol=1e-9, atol=1e-24,
        err_msg=f"Angular residuals {result.diagnostics.get('angular_residuals')}",
    )


@pytest.mark.parametrize("scale,shift", [(0.998,.421),(1.002,.817)])
def test_prepared_y_axis_spin_and_budget(backend, scale, shift):
    beam = Beam.grazing(1.6, "s")
    exit_angle = np.deg2rad(80.90090098499618)
    ray = np.array([np.cos(exit_angle),0.,np.sin(exit_angle)])
    distance = 139.612769046334*scale
    q = 2*np.pi/wavelength_A(ENERGY_EV)*(ray-beam.k_in)
    expected = spin_reference(q, distance)
    stack = LayerStack(Layer("air"),[Layer("film",thickness_nm=100.)],Layer("back"))
    sites = ScatteringRegion("film",[[0.,-distance/2,0.],[0.,distance/2,0.]],[1.,1.],
                             origin_A=(0.,0.,-500.))
    sample = LayeredPowder(stack,[ENERGY_EV],beam,[ray],sites,backend=backend)
    shape = [[SIGMA_DEG,0.,0.]]
    exhausted = OOPConvergence(48.,orders=(16,32,65),spin_shift=shift)
    limited = sample.prepare_continuous(exhausted,fields=beam.polarization)
    try:
        assert limited.resident_bytes == 0
        with pytest.raises(OOPConvergenceError,match="phase bandwidth"):
            limited.run(shape)
    finally:
        limited.release()
    resolved = OOPConvergence(48.,orders=(16,32,385),spin_shift=shift)
    for name,build,run in [
        ("oop_power",{"fields":beam.polarization},{}),
        ("oop_gram",{},{"fields":beam.polarization}),
    ]:
        prepared = sample.prepare_continuous(resolved,**build)
        result = prepared.run(shape,recipe=name,**run)
        assert result.diagnostics["executed"] == name
        np.testing.assert_allclose(result.power.ravel(),[expected,0.],rtol=1e-9,atol=1e-24)
        repeat = prepared.run(shape,recipe=name,**run)
        np.testing.assert_array_equal(result.power,repeat.power)
        prepared.release()
