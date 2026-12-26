"""Discrete populations, independently refined averages and persistent paths."""

import numpy as np
import pytest

from NRSS_XRD import (AzimuthConvergenceError, Beam, Crystal, FiniteDomain, Layer, LayerStack, LayeredScattering,
                      LatticeMomentCache, ScatteringRegion, path_pair_intensity)
from NRSS_XRD.backends import resolve_backend
from NRSS_XRD.harmonics import _normalize_weights
from NRSS_XRD.lattice_moments import _contract_short_grid, _short_moments
from NRSS_XRD.qualification import stable_digest
from NRSS_XRD.qualified_recipes import stage_qualified_recipes
from test_layers import index_layer


def setup(backend):
    stack = LayerStack(Layer("air"), [index_layer("film", 4e-5+1e-6j, thickness_nm=100)],
                       index_layer("back", 9e-5+4e-6j))
    beam = Beam.grazing(1.6, "s")
    u, v = np.array([.16, -.14, .01, 0.]), np.array([.011, .011, -.001, .011])
    rays = np.column_stack((np.sqrt(1-u*u-v*v), u, v))
    plan = LayeredScattering(stack, 2477.6, beam.k_in, rays, backend=backend)
    crystal = Crystal([[0.,0.,0.], [1.6,.8,2.]])
    f = np.array([np.diag([2+.1j,1,.7]), [[.9,.03j,.3],[.03j,1.3,.5],[.3,.5,2.]]])
    domain = FiniteDomain((48,1,1), np.diag([17.,8.,12.]), origin_A=[-399.,0,0])
    g = ScatteringRegion.from_crystal("film", crystal, f, origin_A=[2.,-3.,-540.], domain=domain)
    return plan, g, f


def check_controller(backend):
    p, g, _ = setup(backend)
    z = p.prepare_azimuth(g)
    fields = p.incoming_basis[[0]]
    def texture(angles):
        return 1 + .55 * np.cos(angles - .3) + .2 * np.sin(2 * angles)
    with pytest.raises(AzimuthConvergenceError) as fail:
        z.average(texture, fields=fields, density_bandwidth=2, initial_nodes=257, max_nodes=257)
    assert not fail.value.diagnostics["resolved"]
    assert fail.value.diagnostics["history"][0]["nodes"] == 257
    with pytest.raises(AzimuthConvergenceError, match="metadata"):
        z.average(texture, fields=fields)
    with pytest.raises(AzimuthConvergenceError, match="unresolved"):
        z.average(lambda a: np.exp(2e6 * (np.cos(a-.37)-1)), fields=fields,
                  minimum_width_rad=.001, max_nodes=27)
    with pytest.raises(ValueError):
        z.average(lambda a: -1, density_bandwidth=0, fields=fields)
    with pytest.raises(AzimuthConvergenceError):
        z.average(lambda a: 0, density_bandwidth=0, fields=fields, max_nodes=45)
    with pytest.raises(ValueError, match="positive"):
        z.run([0., .2], weights=[0.,0.], fields=fields)
    nodes = np.array([.83, .7, .7, .21])
    weights = np.array([1.,2.,0.,2.])
    finite = z.run(nodes, weights=weights*8e307, fields=fields)
    expected = z.run(nodes[:], weights=weights, fields=fields)
    assert finite.diagnostics["angular_mode"] == "population"
    np.testing.assert_allclose(p.backend.to_host(finite.power),p.backend.to_host(expected.power), rtol=2e-14)
    a = z.average(texture, density_bandwidth=2, fields=fields,
                  initial_nodes=65, max_nodes=1103, start_rad=.123)
    t = 2*np.pi*(np.arange(1429)+.481)/1429
    b = z.run(t, weights=texture(t), fields=fields)
    assert a.diagnostics["resolved"] and len(a.diagnostics["history"]) >= 4
    assert a.diagnostics["live_mask"] == [True, True, False, True]
    np.testing.assert_allclose(p.backend.to_host(a.power), p.backend.to_host(b.power), rtol=2e-9, atol=2e-10)
    missing = z.average(fields=fields, recipe="sparse")
    assert missing.diagnostics["returned_rays"] == {"direct":3}
    assert "optical_fallback" in missing.diagnostics


def check_cache(backend):
    p, g, response = setup(backend)
    b = p.backend
    rng = np.random.default_rng(172093)
    with b.context():
        cp = b.xp
        for n in (17, 22, 123):
            order = 11
            angles = 2*np.pi*(np.arange(n)+.381)/n
            if n == 22:
                angles += rng.uniform(-.1,.1,n)
            start = .294
            values = rng.normal(size=(2,order,3,4)) + 1j*rng.normal(size=(2,order,3,4))
            lattice = rng.normal(size=(2,n,3,4)) + 1j*rng.normal(size=(2,n,3,4))
            weights = rng.uniform(size=(2,n))
            h = _short_moments(cp, cp.asarray(lattice), angles-start, _normalize_weights(cp, weights, 2, n),
                               order, 32*2**20)
            short = _contract_short_grid(cp,cp.asarray(values),h)
            explicit = path_pair_intensity(values,lattice,angles,weights=weights,optical_start_rad=start,
                                           method="explicit",backend=backend)
            np.testing.assert_allclose(b.to_host(short.power), b.to_host(explicit.power), rtol=2e-13)
    angles = 2*np.pi*(np.arange(191)+.31)/191
    opts = dict(optical_u=np.linspace(-.16,.17,13),optical_v=[.011],optical_spins=27,stencil=11)
    with LatticeMomentCache(5*2**20) as cache:
        prepared = p.prepare_azimuth(g, lattice_cache=cache, **opts)
        kwargs = dict(recipe="harmonic_cached",tolerance=2e-6)
        for k in (0,1):
            field = dict(fields=p.incoming_basis[[k]])
            result = prepared.run(angles, **kwargs, **field)
            assert result.diagnostics["executed_rays"] == {"harmonic_cached":3}
            edited = prepared.with_response(response + .1*np.eye(3))
            edited.run(angles, **kwargs, **field)
            assert cache.info()["hits"] == k+1 and cache.info()["builds"] == k+1
        ell = .6*p.incoming_basis[0]+.8j*p.incoming_basis[1]
        density = .73*np.outer(p.incoming_basis[0],p.incoming_basis[0]) + .27*np.outer(ell,ell.conj())
        mixed = dict(coherency=density,analyzer_basis=[0,1,.3])
        result = prepared.run(angles, **kwargs, **mixed)
        reference = prepared.run(angles, recipe="sparse", tolerance=2e-6, **mixed)
        assert result.diagnostics["executed_rays"] == {"harmonic_cached":3}
        np.testing.assert_allclose(b.to_host(result.power), b.to_host(reference.power), rtol=1e-9, atol=1e-10)
        prepared.run(angles, weights=1+np.cos(angles), **kwargs, **mixed)
        prepared.run(angles, domain=FiniteDomain((1,1,1),np.eye(3)), **kwargs, **mixed)
        assert cache.info()["builds"] == 5 and cache.info()["resident_bytes"] > 0
        assert cache.info()["resident_bytes"] <= cache.info()["max_bytes"]
    assert cache.info()["resident_bytes"] == 0 and cache.info()["entries"] == 0
    tiny = p.prepare_azimuth(g, lattice_cache=LatticeMomentCache(1), **opts)
    fallback = tiny.run(angles, fields=p.incoming_basis[[0]], **kwargs)
    assert fallback.diagnostics["executed_rays"] == {"harmonic":3}


def test_continuous_average():
    check_controller("numpy")


def test_lattice_moment_cache():
    check_cache("numpy")


def check_refined_cache(backend, monkeypatch):
    p, g, _ = setup(backend)
    opts = dict(optical_u=np.linspace(-.16, .17, 13), optical_v=[.009, .011, .013],
                optical_spins=27, stencil=11)
    ell = .6*p.incoming_basis[0] + .8j*p.incoming_basis[1]
    density = .73*np.outer(p.incoming_basis[0], p.incoming_basis[0]) + .27*np.outer(ell, ell.conj())

    def shifted(a):
        return 1 + .5*np.cos(a-.71) + .2*np.sin(2*a)

    weights = dict(texture=shifted, density_bandwidth=2, start_rad=.31)
    with LatticeMomentCache() as cache, p.prepare_azimuth(g, lattice_cache=cache, **opts) as prepared:
        for state in (dict(fields=p.incoming_basis[[1]]), dict(coherency=density, analyzer_basis=[0, 1, .3])):
            before = cache.info()
            result = prepared.average(recipe="harmonic_cached", **state, **weights)
            assert result.diagnostics["requested_recipe"] == "harmonic_cached"
            assert result.diagnostics["returned_rays"] == {"harmonic_cached": 3}
            assert result.diagnostics["checked_recipes"] == dict.fromkeys(
                ("base", "spin", "detector_u", "detector_v", "joint"), {"harmonic_cached": 3}
            )
            first = cache.info()
            assert first["builds"] > before["builds"]
            warm = prepared.average(recipe="harmonic_cached", **state, **weights)
            assert cache.info()["hits"] > first["hits"] and cache.info()["builds"] == first["builds"]
            for recipe in ("direct", "sparse"):
                reference = prepared.average(recipe=recipe, **state, **weights)
                np.testing.assert_allclose(p.backend.to_host(warm.power), p.backend.to_host(reference.power),
                                           rtol=1e-9, atol=1e-11)
        state = dict(fields=p.incoming_basis[[0]])
        paths = prepared.run([0., .73], **state, recipe="harmonic_cached", tolerance=1e-6, return_paths=True)
        assert paths.diagnostics["executed_rays"] == {"direct": 3}
        assert paths.paths.shape == (4, 2, 2, 2, 2, 2)

        cls = type(prepared)
        original = cls._run
        for axis, shape in zip(("spin", "detector_u", "detector_v", "joint"),
                               ((13, 3, 41), (25, 3, 27), (13, 5, 27), (25, 5, 41)), strict=True):
            temporary = []

            def fail_axis(self, *args, **kwargs):
                result = original(self, *args, **kwargs)
                if kwargs.get("recipe") != "harmonic_cached":
                    return result
                if self is not prepared:
                    temporary.append(self)
                if result.diagnostics["optical_nodes"] == shape:
                    result.power[p.valid] *= 1.01
                return result

            with monkeypatch.context() as patch:
                patch.setattr(cls, "_run", fail_axis)
                fallback = prepared.average(recipe="harmonic_cached", **state)
            assert fallback.diagnostics["optical_fallback"] == f"{axis} optical check failed"
            assert fallback.diagnostics["returned_rays"] == {"direct": 3}
            assert len(temporary) == 4 and all(trial._table is None for trial in temporary)
            assert prepared._table is not None and cache.info()["resident_bytes"] > 0

    for size, reason in ((1, "base lattice cache unavailable"), (150000, None)):
        with LatticeMomentCache(size) as cache, p.prepare_azimuth(g, lattice_cache=cache, **opts) as prepared:
            result = prepared.average(recipe="harmonic_cached", **state)
            assert result.diagnostics.get("optical_fallback") == reason
            assert result.diagnostics["returned_rays"] == {("direct" if reason else "harmonic_cached"): 3}
            assert cache.info()["resident_bytes"] <= size
            if reason is None:
                assert cache.info()["evictions"] > 0


def test_continuous_refined_cache(monkeypatch):
    check_refined_cache("numpy", monkeypatch)


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_reuse_resolved_angular_quadrature(backend):
    p, g, _ = setup(backend)
    field = p.incoming_basis[[1]].copy()
    offset = [.21]
    texture = lambda angle: 1 + .7*np.cos(angle-offset[0])
    prepared = p.prepare_azimuth(g)
    snapshot = prepared.prepare_quadrature(texture, density_bandwidth=1, fields=field)
    audited = prepared.average(texture, density_bandwidth=1, fields=field)
    assert snapshot.weights.sum() == pytest.approx(1.)
    assert snapshot.challenge_weights.sum() == pytest.approx(1.)
    assert len(snapshot.challenge_weights) > len(snapshot.weights)
    assert not snapshot.weights.flags.writeable
    offset[0] += 1.7
    field[:] = np.nan
    replayed = snapshot.run()
    assert replayed.diagnostics["positional_evaluations"] == 1
    assert replayed.diagnostics["quadrature_reused"]
    np.testing.assert_array_equal(p.backend.to_host(replayed.power), p.backend.to_host(audited.power))
    p.energy_eV += 1.
    with pytest.raises(ValueError, match="plan changed"):
        snapshot.run()


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_response_edit_revalidates_independent_angular_grids(backend):
    solver, grain, contrast = setup(backend)
    fields = solver.incoming_basis[[1]]
    texture = lambda angle: 1. + .5*np.cos(angle-.23)
    plan = solver.prepare_azimuth(grain)
    snapshot = plan.prepare_quadrature(texture, density_bandwidth=1, fields=fields, max_nodes=2003)
    update = contrast.copy()
    update[1, 2, 0] += .67j
    update[1, 0, 2] += .67j
    with pytest.raises(ValueError, match="frozen texture"):
        snapshot.revalidate_response(update)
    checked = snapshot.revalidate_response(update, texture=texture)
    expected = plan.with_response(update)
    try:
        direct = expected.average(texture, density_bandwidth=1, fields=fields, start_rad=.41, max_nodes=2003)
        np.testing.assert_allclose(solver.backend.to_host(checked.power), solver.backend.to_host(direct.power),
                                   rtol=3e-6, equal_nan=True)
    finally:
        expected.release()
    assert len(checked.diagnostics["proposal_checks"]) == 3


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_snapshot_rejects_changed_geometry_and_propagation(backend, monkeypatch):
    solver, grain, response = setup(backend)
    fields = solver.incoming_basis[[0]].copy()
    prepared = solver.prepare_azimuth(grain)
    frozen = prepared.prepare_quadrature(fields=fields)
    expected = solver.backend.to_host(frozen.run().power)
    new_stack = LayerStack(Layer("air"), [index_layer("film", 5e-5+3e-6j, thickness_nm=100)], Layer("back"))
    changes = dict(stack=new_stack, valid=~solver.valid, k_out=solver.k_out[::-1],
                   q_lab_Ainv=solver.q_lab_Ainv[::-1], incoming_basis=solver.incoming_basis[::-1],
                   outgoing_basis=solver.outgoing_basis[:, ::-1], trial_workspace_bytes=1024*1024)
    for attribute, new in changes.items():
        with monkeypatch.context() as change:
            change.setattr(solver, attribute, new)
            with pytest.raises(ValueError, match="plan changed"):
                frozen.run()
            with pytest.raises(ValueError, match="plan changed"):
                frozen.revalidate_response(response)
    fresh = LayeredScattering(new_stack, solver.energy_eV, solver.k_in, solver.k_out, backend=backend)
    with fresh.prepare_azimuth(grain) as updated:
        observed = fresh.backend.to_host(updated.average(fields=fields).power)
    assert np.nanmax(abs(observed-expected)) > .01*np.nanmax(expected)
    with pytest.raises(ValueError, match="WRITEABLE"):
        solver.valid.flags.writeable = True
    prepared.release()
    np.testing.assert_array_equal(solver.backend.to_host(frozen.run().power), expected)


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_response_sequence_uses_exact_scope_with_off_axis_analyzer(backend, tmp_path, monkeypatch):
    solver, grain, contrast = setup(backend)
    edits = np.array([.11*contrast, -.23j*contrast])
    angle = np.linspace(.1, .9, 7)
    coefficients = [[.1, .7], [.5, -.4]]
    options = dict(weights=np.arange(1., 8.), fields=solver.incoming_basis,
                   analyzer_basis=[0., 1., .27])
    with solver.prepare_azimuth(grain) as plan:
        scope = plan.response_sequence_scope(angle, contrast, edits, coefficients, **options)
        digest = stable_digest("physical response sequence test")
        staged = stage_qualified_recipes(tmp_path/"staged", {scope: "angular_gram"},
                                         plan_digest=digest, evidence_digest=digest)
        monkeypatch.setenv("NRSS_XRD_QUALIFICATION_STAGE", str(staged.parent))
        found = plan.run_response_sequence(angle, contrast, edits, coefficients, recipe="auto",
                                           recipe_registry=staged, **options)
        oracle = plan.run_response_sequence(angle, contrast, edits, coefficients, **options)
        assert found.diagnostics["executed"] == "angular_gram"
        np.testing.assert_allclose(solver.backend.to_host(found.power), solver.backend.to_host(oracle.power),
                                   rtol=1e-11, atol=1e-12)
        changed = plan.run_response_sequence(angle[::-1], contrast, edits, coefficients, recipe="auto",
                                             recipe_registry=staged, **options)
        assert changed.diagnostics["executed"] == "direct_edits"


@pytest.mark.gpu
def test_continuous_and_cached_cuda(monkeypatch):
    assert resolve_backend("cupy").device is not None
    check_controller("cupy")
    check_cache("cupy")
    check_refined_cache("cupy", monkeypatch)
