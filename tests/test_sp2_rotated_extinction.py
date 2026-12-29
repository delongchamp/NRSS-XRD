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
