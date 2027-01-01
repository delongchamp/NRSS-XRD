"""Analytical crossed-analyzer test for an isotropic site with rotated lab E.

An index-matched specular geometry has no reflected propagation channels.
For one unit scalar site, each orientation gives the same power. An analyzer
offset by eta from the transverse projection of unit E measures
||P_out E||^2 [cos(eta)^2, sin(eta)^2]. Require success even at extinction.
"""

import numpy as np
import pytest

from NRSS_XRD import Beam, Layer, LayeredPowder, LayerStack, OOPConvergence, ScatteringRegion


@pytest.fixture(scope="module", params=["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def backend(request):
    return request.param


@pytest.fixture(scope="module", params=[0.0, 45.0], ids=["s", "mixed45"])
def field(request):
    beam = Beam.grazing(1.6, "s")
    # Construct a real Jones vector independently of the solver's field rotation.
    alpha = np.deg2rad(request.param)
    s = np.array([0.0, 1.0, 0.0])
    e = s * np.cos(alpha) + np.cross(beam.k_in, s) * np.sin(alpha)
    return beam, e


@pytest.fixture(scope="module", params=[0.0, 1e-5, 1e-3], ids=["dark", "weak", "control"])
def case(field, request, backend):
    beam, e = field
    ray = beam.k_in * [1.0, 1.0, -1.0]
    stack = LayerStack(Layer("air"), [Layer("film", thickness_nm=100.0)], Layer("back"))
    site = ScatteringRegion("film", [[0.0, 0.0, 0.0]], [1.0], origin_A=(0.0, 0.0, -500.0))
    projected = e - (e @ ray) * ray
    a = projected / np.linalg.norm(projected)
    eta = request.param
    axis = np.cos(eta) * a + np.sin(eta) * np.cross(ray, a)
    expected = (1.0 - (e @ ray)**2) * np.array([np.cos(eta)**2, np.sin(eta)**2])
    # Check the formula independently by projecting onto the two real analyzer axes.
    np.testing.assert_allclose(
        np.square([e @ axis, e @ np.cross(axis, ray)]), expected, rtol=1e-9, atol=1e-25,
    )
    sample = LayeredPowder(stack, [2477.6], beam, [ray], site, analyzer_basis=axis, backend=backend)
    conv = OOPConvergence(48.0, orders=(16, 8, 9))
    fixed = sample.prepare_continuous(conv, fields=e)
    variable = sample.prepare_continuous(conv)
    yield sample, conv, e, fixed, variable, expected
    fixed.release()
    variable.release()


@pytest.mark.parametrize("recipe", [
    "oop_nested", "oop_blocked", "oop_fixed_retained", "oop_power", "oop_multi_retained", "oop_gram",
])
def test_crossed_analytic_power(case, recipe):
    sample, conv, e, fixed, variable, expected = case
    params = [[16.0, 0.0, 0.0]]
    if recipe in ("oop_nested", "oop_blocked"):
        result = sample.run_continuous(conv, params, fields=e, recipe=recipe)
    elif recipe in ("oop_fixed_retained", "oop_power"):
        result = fixed.run(params, recipe=recipe)
    else:
        result = variable.run(params, fields=e, recipe=recipe)
    assert result.diagnostics["executed"] == recipe
    assert result.power.shape == (1, 1, 1, 2, 1)
    np.testing.assert_allclose(result.power[0, 0, 0, :, 0], expected, rtol=1e-7, atol=1e-24)


@pytest.mark.parametrize("eta", [-1e-5, 1e-5])
@pytest.mark.parametrize("ellipticity", [1e-6, 1e-4])
def test_elliptical_helicities_and_incoherent_states(backend, eta, ellipticity):
    beam = Beam.grazing(1.6,"s")
    ray = beam.k_in*[1.,1.,-1.]
    s = beam.polarization.real
    p = np.cross(beam.k_in,s)
    a = (s+p)/np.sqrt(2.)
    b = (s-p)/np.sqrt(2.)
    fields = (a+1j*ellipticity*np.array([1.,-1.])[:,None]*b)/np.sqrt(1+ellipticity**2)
    projected = a-(a @ ray)*ray
    projected /= np.linalg.norm(projected)
    axis = np.cos(eta)*projected+np.sin(eta)*np.cross(ray,projected)
    analyzer = np.stack([axis,np.cross(axis,ray)])
    analytic = abs(analyzer @ fields.T)**2
    density = fields[...,None]*fields[:,None,:].conj()
    coherencies = np.concatenate([density,(.27*density[0]+.73*density[1])[None]])
    expected = np.column_stack([analytic,.27*analytic[:,0]+.73*analytic[:,1]])
    stack = LayerStack(Layer("air"),[Layer("film",thickness_nm=100.)],Layer("back"))
    site = ScatteringRegion("film",[[0.,0.,0.]],[1.],origin_A=(0.,0.,-500.))
    sample = LayeredPowder(stack,[2477.6],beam,[ray],site,analyzer_basis=axis,backend=backend)
    prepared = sample.prepare_continuous(OOPConvergence(48.,orders=(16,8,9)))
    try:
        pure = prepared.run([[16.,0.,0.]],fields=fields,recipe="oop_gram")
        result = prepared.run([[16.,0.,0.]],coherency=coherencies,recipe="oop_gram")
        assert pure.diagnostics["executed"] == result.diagnostics["executed"] == "oop_gram"
        np.testing.assert_allclose(pure.power[0,0,0],analytic,rtol=1e-7,atol=1e-24)
        # Converting an ensemble to a complex128 density rounds unit-scale entries.
        # Keep that representation error separate from the Jones projection gate.
        input_roundoff = np.finfo(float).eps*np.linalg.norm(coherencies,axis=(1,2)).max()
        np.testing.assert_allclose(result.power[0,0,0],expected,rtol=1e-7,atol=input_roundoff)
    finally:
        prepared.release()
