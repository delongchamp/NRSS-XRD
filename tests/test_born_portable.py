"""Portable Born selection, analytical limits and bounded allocation recovery."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json

import numpy as np
import pytest

import NRSS_XRD as x
from NRSS_XRD import _born_resources as resources
from NRSS_XRD import coherence_window as window
from NRSS_XRD._born_planner import Route, Work, choose
from NRSS_XRD._born_resources import BornResources, Headroom

CELL = np.diag([8., 5., 7.])
MOTIF = [[0., 0., 0.]]
Q = [[0., 0., 0.], [np.pi/4, 0., 0.], [-np.pi/4, 0., 0.]]


def test_planner_keeps_independent_certificates_and_resources():
    work = Work(9, 100, 9, 3, 64 << 20, True)
    real = Route("gaussian_pair", "finite_plane", 17, 1e-14)
    reciprocal = Route("gaussian_fast", "reciprocal", 2, 2e-14)
    live = 256 << 20
    first, second = (work.admit(route, live, live) for route in (real, reciprocal))
    assert choose([first, second]) == second
    assert first.tile > 0 and second.tile > 0
    assert first.host_bytes < first.device_bytes
    assert choose([first, replace(second, exclusion="reciprocal tail exhausted")]) == first
    assert choose([replace(first, exclusion="real tail exhausted"), second]) == second
    assert choose([work.admit(route, live, 16384) for route in (real, reciprocal)]) is None
    assert choose([work.admit(route, 0, live) for route in (real, reciprocal)]) is None


def test_portable_host_cap_counts_existing_rss_once(monkeypatch):
    mib = 1 << 20
    readings = iter([(1024*mib, 100*mib, 256*mib, "hidden"),
                     (1024*mib, 112*mib, 256*mib, "hidden"),
                     (50*mib, 114*mib, 256*mib, "hidden"),
                     (1024*mib, 300*mib, 256*mib, "hidden")])
    monkeypatch.setattr(resources, "_host", lambda: next(readings))
    admission = BornResources(x.backends.resolve_backend("numpy"))
    assert admission.read().host == 144*mib
    assert admission.read().host == 40*mib
    assert admission.read().host == 0


def test_aligned_gaussian_both_references_and_zero(monkeypatch):
    domain = x.CoherenceDomain((20., 20., 20.), envelope="gaussian")
    expected = (2*np.pi)**1.5*200**3/np.linalg.det(CELL)*5.
    for reference, center in ((None, expected), ("uniform", 0.)):
        result = domain.born(CELL, MOTIF, Q, [1.+2j], reference=reference, workspace_bytes=4096)
        np.testing.assert_allclose(result.per_cell[:, 0, 0].real, [center, expected, expected])
        assert result.mean_amplitude is None and result.per_window is None
        assert result.diagnostics["algorithm"] == "reciprocal"
        assert result.diagnostics["born_policy"]["routes"][0]["exclusion"]
        json.dumps(result.diagnostics, allow_nan=False)
    result = domain.born(CELL, MOTIF, Q, [0.], reference="uniform")
    assert result.diagnostics["algorithm"] == "zero"
    np.testing.assert_array_equal(result.per_cell, 0.)
    monkeypatch.setenv("NRSS_XRD_BORN_AUTO", "0")
    with pytest.raises(x.CoherenceConvergenceError, match="gaussian_pair.*lag radius"):
        domain.born(CELL, MOTIF, Q, [1.+2j])


def test_center_limit_cannot_cast_an_unsafe_reciprocal_index():
    domain = x.CoherenceDomain((20., 20., 20.), envelope="gaussian")
    with pytest.raises(x.CoherenceConvergenceError, match="reciprocal order center"):
        domain.born(CELL, MOTIF, [[1e18, 0., 0.]], [1.])


def test_live_headroom_checked_before_launch_and_on_retry(monkeypatch):
    domain = x.CoherenceDomain((2.,)*3, envelope="gaussian")
    q = Q[1:]
    real = domain.born(CELL, MOTIF, q, [1.+2j], method="gaussian_pair")
    original = window._execute_smooth
    methods = []

    def fail_once(medium, *args):
        methods.append(args[-2].method)
        if args[-2].algorithm == "reciprocal":
            raise MemoryError("isolated allocation test")
        return original(medium, *args)

    monkeypatch.setattr(window, "_execute_smooth", fail_once)
    result = domain.born(CELL, MOTIF, q, [1.+2j])
    assert methods == ["gaussian_fast", "gaussian_pair"]
    policy = result.diagnostics["born_policy"]
    assert policy["selected"] == "gaussian_fast" and policy["executed"] == "gaussian_pair"
    assert policy["reason"] == "allocation-fallback" and len(policy["retry_history"]) == 1
    np.testing.assert_array_equal(result.per_cell, real.per_cell)

    good = Headroom(1 << 30, 0, "mock", None, 0, None, None, None)
    bad = replace(good, host=0)
    methods.clear()
    reads = iter([good, good, bad])
    monkeypatch.setattr(BornResources, "read", lambda self: next(reads))
    with pytest.raises(MemoryError, match="minimum tile"):
        domain.born(CELL, MOTIF, q, [1.+2j])
    assert methods == []

    reads = iter([good, good, good, bad])
    with pytest.raises(MemoryError, match="no admitted fallback"):
        domain.born(CELL, MOTIF, q, [1.+2j])
    assert methods == ["gaussian_fast"]


def test_scientific_error_is_not_retried(monkeypatch):
    methods = []

    def invalid(medium, *args):
        methods.append(args[-2].method)
        raise x.CoherenceConvergenceError("invalid tested moment")

    monkeypatch.setattr(window, "_execute_smooth", invalid)
    with pytest.raises(x.CoherenceConvergenceError, match="invalid tested moment"):
        x.CoherenceDomain((2.,)*3, envelope="gaussian").born(CELL, MOTIF, Q[1:], [1.])
    assert methods == ["gaussian_fast"]


def test_ragged_batches_per_ray_factors_and_concurrent_calls():
    domain = x.CoherenceDomain((2., 1.5, 1.), envelope="gaussian")
    motif = [[.11, .23, .41], [.76, .3, .05]]
    q = np.asarray([[np.pi/8, 0., 0.], [.13, .18, .23], [-.15, .34, -.43]])
    factors = np.arange(54).reshape(3, 2, 3, 3)/30 + .2j
    small = domain.born(CELL, motif, q, factors, workspace_bytes=4096, rtol=2e-11)
    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(lambda k: domain.born(CELL, motif, q, factors+k, rtol=2e-11), (0, .1))
    np.testing.assert_allclose(small.per_cell, a.per_cell, atol=1e-12, rtol=1e-11)
    assert not np.array_equal(b.per_cell, a.per_cell)
    translated = domain.born(CELL, np.asarray(motif)+[1, -2, 1], q, factors, rtol=2e-11)
    np.testing.assert_allclose(translated.per_cell, a.per_cell, atol=1e-12, rtol=1e-11)


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_exponential_axis_infinite_sum(backend):
    lengths = np.array([2.3, 1.1, 3.2])
    domain = x.CoherenceDomain(lengths/10, envelope="exponential")
    q = np.array(Q)
    phase = q*np.diag(CELL)
    r = np.exp(-np.diag(CELL)/lengths)
    analytic = np.prod((1-r*r)/(1-2*r*np.cos(phase)+r*r), axis=1)
    explicit = []
    for radius in (14, 24):
        lags = np.arange(-radius, radius+1)
        explicit.append(np.prod(np.sum(r[:, None]**abs(lags)*np.exp(-1j*phase[..., None]*lags), axis=-1), axis=1))
    np.testing.assert_allclose(explicit[-1], explicit[0], atol=1e-12)
    np.testing.assert_allclose(explicit[-1], analytic, atol=1e-12)
    medium = x.backends.resolve_backend(backend)
    for method in ("auto", "exponential_pair", "exponential_fast"):
        result = domain.born(CELL, MOTIF, q, [1.+2j], backend=backend, method=method)
        np.testing.assert_allclose(medium.to_host(result.per_cell[:, 0, 0]), 5*analytic, atol=1e-12)


@pytest.mark.gpu
@pytest.mark.parametrize("nodes", [9, 10, 37])
def test_tracked_portable_signed_roll(nodes):
    t = np.arange(nodes)*360/nodes
    weights = 1+.6*np.cos(np.deg2rad(4*t))+.2*np.sin(np.deg2rad(t))
    experiment = x.Experiment.track_bragg([[0, 0, 1]], roll_zero_uvw=[0, 1, 0],
                                           roll_angles_deg=t, roll_weights=weights, f0_mode="as_tabulated")
    crystal = x.Crystal(MOTIF, cell=CELL, site_ids=["a"])
    mat = x.Material(1, "xx", x.OpticalConstants.constant(np.diag([1., 0., 0.])))
    beam = x.Beam((0., 0., 1.), fields=[[0., 1., 0.]])
    model = x.Diffraction(crystal, {1: mat}, {"a": 1}, {"Energies": [2477.6]},
                          beam=beam, experiment=experiment, backend="cupy")
    result = model.run(return_xarray=False)
    assert result.provenance["born_policy"]["executed"] == ("harmonic" if nodes == 37 else "explicit")
    table = result.to_xarray()
    np.testing.assert_allclose(table.J_sp_mean.values[0, 0, :, 0, 0], .5, atol=1e-12)
    np.testing.assert_allclose(table.I_analyzed_signed.values[0, 0, :, 0, 0], .375+.6/16, atol=1e-12)
