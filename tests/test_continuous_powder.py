"""Independent controls for spin physics, native outputs and memory recovery."""

import json

import numpy as np
import pytest
from scipy.special import jv

import NRSS_XRD as xrd
from NRSS_XRD._powder_bessel import bessel_ladder
from NRSS_XRD._powder_runtime import PowderMemoryError
from NRSS_XRD.conventions import rotation

METHODS = ("direct", "fourier_bessel", "split_fft")


def _rays():
    return np.array([[0.0, 0.0, -1.0], [0.6, 0.0, 0.8], [0.8, 0.0, 0.6], [0.48, 0.64, 0.6]])


def _trial(texture, *, backend="numpy", experiment=None, options=None, anisotropic=False):
    a = np.array([[5., 1.2, -.5], [0., 6., .9], [0., 0., 4.]])
    sites = ["A", "B", "C"]
    positions = [[.2, .3, .4], [-.4, .8, 1.5], [1.1, .4, -.8]]
    u = np.eye(3) * .01
    crystal = xrd.Crystal(positions, elements=["S"]*3, site_ids=sites, cell=a, occupancy=[1., .65, .8],
                          displacement_A2=[u, u * 2, np.diag([.02, .05, .07]) if anisotropic else u])
    first = np.array([[3-.1j, .17, .5j], [.17, 4-.3j, .4], [.5j, .4, 7-2j]])
    second = np.array([[2-.6j, .25, .31], [.25, 3-.2j, .15j], [.31, .15j, 2-.4j]])
    mats = {i: xrd.Material(i, str(i), xrd.OpticalConstants.constant(tensor))
            for i, tensor in enumerate([first, second], 1)}
    sid = xrd.SiteMap(dict(A=1, B=2, C=2), frames={"A": rotation([1, 2, 1], 18)},
                      tensor_frames={"B": "lab", "C": "specimen"})
    if experiment is None:
        domain = xrd.FiniteDomain((2, 1, 3), a, origin_A=(4., 2., 3.))
        experiment = xrd.Experiment.powder_rays(_rays(), domain=domain, f0_mode="as_tabulated",
                                                analyzer_weights=[.8, .3],
                                                specimen_rotation=rotation([1, 1, 1], 32))
    rho = np.array([[.6, .2j, 0], [-.2j, .4, 0], [0, 0, 0]])
    return xrd.Diffraction(crystal, mats, sid, {"Energies": [2400., 2477.6, 2400.]}, experiment=experiment,
                           beam=xrd.Beam(coherency=rho), texture=texture, backend=backend, backend_options=options)


def _outer():
    return xrd.Texture([np.eye(3), rotation([1, 0, 0], 180), rotation([1, 2, 3], 22)],
                       weights=[4., 3., 1.], valid=[True, True, False])


def _explicit(base, axis, count=121, shift=.319):
    matrices = np.array([rotation(axis, a) for a in (np.arange(count) + shift) * 360 / count])
    stacked = (matrices[None] @ base.rotations[:, None]).reshape(-1, 3, 3)
    return xrd.Texture(stacked, weights=np.repeat(base.weights / count, count), valid=np.repeat(base.valid, count))


def test_continuous_request_and_legacy_count():
    old = xrd.Texture.powder_2d(48, axis=(1, 0, 0))
    np.testing.assert_array_equal(old.rotations, xrd.Texture.spin((1, 0, 0), np.arange(48) * 7.5).rotations)
    with pytest.raises(ValueError, match="without n_spin"):
        xrd.Texture.powder_2d(48, method="direct")
    with pytest.raises(ValueError, match="either"):
        xrd.Texture.powder_2d(base=_outer(), base_rotation=np.eye(3))
    with pytest.raises(ValueError, match="positive"):
        xrd.Texture.powder_2d(rtol=0, atol=0)
    continuous = xrd.Texture.powder_2d(base=_outer(), axis=(1, 0, 1))
    assert continuous.coverage == .875
    with pytest.raises(ValueError, match="no single"):
        _ = continuous.rotation
    with pytest.raises(ValueError):
        continuous.axis[0] = 0
    mix = xrd.Texture.mixture([continuous, continuous], [1, 2])
    assert mix.coverage == pytest.approx(continuous.coverage)
    with pytest.raises(TypeError):
        xrd.Texture.mixture([continuous, old], [1, 2])


@pytest.mark.parametrize("method", METHODS)
def test_against_closed_form_scalar_pair(method):
    p = [1.7, -.6, .9]
    offsets = [[0, 0, 0], p]
    alpha = np.array([2-.4j, 3-1.1j])
    crystal = xrd.Crystal(offsets, site_ids=["A", "B"])
    materials = {i + 1: xrd.Material(i + 1, str(i), xrd.OpticalConstants.constant(value))
                 for i, value in enumerate(alpha)}
    result = xrd.Diffraction(crystal, materials, {"A": 1, "B": 2}, {"Energies": [2477.6]},
                             experiment=xrd.Experiment.powder_rays(_rays(), f0_mode="as_tabulated"),
                             texture=xrd.Texture.powder_2d(method=method)).run()
    q = result.q_lab_xyz.values[0]
    cross = (alpha[0].conj() * alpha[1] * np.exp(-1j * q[:, 2] * p[2])).real
    expected = np.sum(abs(alpha)**2) + 2*cross*jv(0, np.linalg.norm(q[:, :2], axis=1)*np.linalg.norm(p[:2]))
    channels = result.analyzer_basis_xyz.values[..., 0]**2
    np.testing.assert_allclose(result.I_analyzed.values[0, :, :, 0], channels * expected[:, None], atol=9e-13)


@pytest.mark.parametrize("method", METHODS)
def test_continuous_tilted_mixed_tensor_orientation_and_snapshot(method, tmp_path):
    axis = [.2, -.5, 1.]
    outer = _outer()
    reference = _trial(_explicit(outer, axis)).run()
    textured = xrd.Texture.powder_2d(base=outer, axis=axis, method=method, rtol=3e-12, atol=1e-12)
    trial = _trial(textured)
    captured = trial.prepare()
    observed = trial.run()
    np.testing.assert_array_equal(observed.energy_eV, [2400, 2477.6, 2400])
    np.testing.assert_allclose(observed.I_analyzed, reference.I_analyzed, rtol=2e-12, atol=2e-12)
    np.testing.assert_array_equal(observed.q_lab_xyz, reference.q_lab_xyz)
    np.testing.assert_array_equal(observed.valid, reference.valid)
    assert observed.texture_coverage.item() == .875
    assert trial.scattering_data.provenance["powder_2d"]["selected_methods"] == [method]
    trial.to_netcdf(tmp_path / "powder.nc")
    trial.write_run_config(tmp_path / "powder.json")
    np.testing.assert_array_equal(xrd.read_netcdf(tmp_path / "powder.nc").I_analyzed, observed.I_analyzed)
    trial.update_material(xrd.Material(1, "changed", xrd.OpticalConstants.constant(30.)))
    assert not np.allclose(trial.run().I_analyzed, observed.I_analyzed)
    np.testing.assert_allclose(captured.run().to_xarray().I_analyzed, observed.I_analyzed)
    assert json.loads(observed.attrs["provenance_json"])["powder_2d"]["outer_poses"] == 3


def test_anisotropic_displacements_route():
    axis = (1, 2, 3)
    base = _outer()
    reference = _trial(_explicit(base, axis), anisotropic=True).run()
    result = _trial(xrd.Texture.powder_2d(base=base, axis=axis), anisotropic=True).run()
    np.testing.assert_allclose(result.I_analyzed, reference.I_analyzed, atol=1e-11, rtol=1e-11)
    for method in METHODS[1:]:
        trial = _trial(xrd.Texture.powder_2d(method=method), anisotropic=True)
        with pytest.raises(ValueError, match="isotropic"):
            trial.run()


@pytest.mark.parametrize("name", ("panel", "bins"))
def test_panel_and_binned_native_reductions(name):
    if name == "panel":
        mask = np.array([[False, False, True], [False, True, False]])
        detector = xrd.DetectorPanel((2, 3), [3., 2., 8.], [.5, .4], mask=mask)
        ex = xrd.Experiment.fixed_panel(detector, f0_mode="as_tabulated")
    else:
        ex = xrd.Experiment.powder([.03, .3, .9], [0., 1., 5.], azimuth_zero=(1, 0, 0),
                                   radial_order=2, azimuth_order=3, f0_mode="as_tabulated")
    explicit = _trial(_explicit(_outer(), (0, 0, 1)), experiment=ex).run()
    for method in METHODS:
        job = _trial(xrd.Texture.powder_2d(base=_outer(), method=method), experiment=ex)
        native = job.run(return_xarray=False)
        assert native.native["I_analyzed"].dtype == np.float64
        data = native.to_xarray()
        assert data.I_analyzed.dims == explicit.I_analyzed.dims
        np.testing.assert_array_equal(data.valid, explicit.valid)
        np.testing.assert_allclose(data.I_analyzed, explicit.I_analyzed, atol=1e-12)
        var = "I_pixel_solid_angle" if name == "panel" else "I_integral"
        np.testing.assert_allclose(data[var], explicit[var], atol=1e-12)


def test_split_motif_reuse_and_workspace_error():
    texture = xrd.Texture.powder_2d(base=_outer(), method="split_fft")
    job = _trial(texture)
    first = job.run()
    assert job.scattering_data.provenance["powder_2d"]["cache_hits"] == 0
    domain = job.experiment.domain
    job.experiment = xrd.Experiment.powder_rays(_rays(), domain=xrd.FiniteDomain((3, 2, 3), domain.repeat_vectors_A),
                                               f0_mode="as_tabulated",
                                               specimen_rotation=job.experiment.specimen_rotation,
                                               analyzer_weights=[.8, .3])
    reused = job.run()
    assert job.scattering_data.provenance["powder_2d"]["cache_hits"] > 0
    fresh = _trial(texture, experiment=job.experiment).run()
    np.testing.assert_allclose(fresh.I_analyzed, reused.I_analyzed, atol=1e-12)
    assert not np.allclose(first.I_analyzed, reused.I_analyzed)
    with pytest.raises(PowderMemoryError, match="workspace allowance"):
        _trial(texture, options={"workspace_bytes": 128}).run()


def test_split_motif_tile_reuse_requires_identical_angular_rules():
    from NRSS_XRD._powder_runtime import PowderCache

    cache = PowderCache()
    first = np.arange(0, 6)
    second = np.arange(6, 12)
    cache.put((("geometry", 0, 6), 30, .37), first, 1024)
    cache.put((("geometry", 6, 6), 30, .37), second, 1024)
    parts = cache.covering((("geometry", 3, 7), 30, .37))
    np.testing.assert_array_equal(np.concatenate(parts), np.arange(3, 10))
    assert not cache.covering((("geometry", 3, 7), 30, 0.))
    assert not cache.covering((("geometry", 3, 10), 30, .37))
    assert not cache.covering((("other-rays", 3, 7), 30, .37))


def _ladder(xp, values):
    reference = jv(np.arange(640)[:, None], values)
    result = bessel_ladder(xp, xp.asarray(values), len(reference) - 1)
    if xp is not np:
        result = xp.asnumpy(result)
    np.testing.assert_allclose(result, reference, rtol=3e-10, atol=3e-14)


def test_bessel_coefficients_at_zero_and_high_order():
    _ladder(np, np.r_[0, 1e-100, 1e-20, 1e-5, 2.4048255577, 5.5200781103, np.geomspace(.01, 535, 61)])


@pytest.mark.gpu
def test_cuda_continuous_ladders_and_native_power():
    cp = pytest.importorskip("cupy")
    if "cupy" not in xrd.available_backends():
        pytest.skip("CUDA device unavailable")
    _ladder(cp, np.r_[0, 1e-40, 1e-16, 1e-5, 2.4048255577, np.geomspace(.01, 535, 61)])
    for method in METHODS:
        request = xrd.Texture.powder_2d(base=_outer(), axis=[1, 2, 3], method=method)
        control = _trial(request).run()
        device = _trial(request, backend="cupy").run(return_xarray=False)
        assert isinstance(device.native["I_analyzed"], cp.ndarray)
        np.testing.assert_allclose(device.to_xarray().I_analyzed, control.I_analyzed, atol=2e-11, rtol=2e-11)


def test_prepare_and_native_run_honor_host_allowance(monkeypatch):
    request = xrd.Texture.powder_2d(method="direct")
    captured = _trial(request).prepare()
    monkeypatch.setenv("NRSS_XRD_HOST_BUDGET_MIB", "1")
    with pytest.raises(PowderMemoryError, match="RAM allowance"):
        captured.run()
    with pytest.raises(PowderMemoryError, match="host preparation"):
        _trial(request).run()


def test_nonfinite_or_unexpected_exception_does_not_fallback(monkeypatch):
    from NRSS_XRD import _powder_runtime as runtime

    def defect(*args):
        raise RuntimeError("unexpected kernel shape error")

    monkeypatch.setattr(runtime, "direct_power", defect)
    with pytest.raises(RuntimeError, match="unexpected kernel shape error"):
        _trial(xrd.Texture.powder_2d(method="direct")).run()


@pytest.mark.gpu
@pytest.mark.parametrize("fault", ("first_tile", "middle_tile", "fft", "publication"))
def test_cuda_allocation_recovery_does_not_double_count(fault, monkeypatch):
    cp = pytest.importorskip("cupy")
    if "cupy" not in xrd.available_backends():
        pytest.skip("CUDA device unavailable")
    from NRSS_XRD import _powder_runtime as runtime
    from NRSS_XRD.results import DiffractionResult

    request = xrd.Texture.powder_2d(base=_outer(), method="split_fft" if fault == "fft" else "direct")
    cpu = _trial(request).run()
    options = {"device": 0, "workspace_bytes": 120000} if fault == "middle_tile" else {"device": 0}
    job = _trial(request, backend="auto", options=options)
    hits = 0
    if fault in ("first_tile", "middle_tile"):
        original = runtime.direct_power

        def interrupt(motif, *args):
            nonlocal hits
            if motif.xp is cp:
                hits += 1
                if hits == (3 if fault == "middle_tile" else 1):
                    raise cp.cuda.memory.OutOfMemoryError(4096, 12288)
            return original(motif, *args)

        monkeypatch.setattr(runtime, "direct_power", interrupt)
    elif fault == "fft":
        original = runtime._Fourier.__call__

        def interrupt(fft, *args):
            nonlocal hits
            if fft.xp is cp:
                hits += 1
                if hits == 3:
                    raise cp.cuda.cufft.CuFFTError(2)
            return original(fft, *args)

        monkeypatch.setattr(runtime._Fourier, "__call__", interrupt)
    else:
        original = DiffractionResult.to_xarray

        def interrupt(result):
            nonlocal hits
            if result._backend.name == "cupy":
                hits += 1
                raise MemoryError("injected publication allocation failure")
            return original(result)

        monkeypatch.setattr(DiffractionResult, "to_xarray", interrupt)

    observed = job.run()
    np.testing.assert_allclose(cpu.I_analyzed, observed.I_analyzed, atol=2e-11, rtol=1e-11)
    np.testing.assert_array_equal(cpu.valid, observed.valid)
    attempts = job.scattering_data.provenance["powder_2d"]["attempts"]
    if fault == "publication":
        assert hits == 2
        assert [a["backend"] for a in attempts] == ["cupy", "cupy", "numpy"]
    else:
        assert [a["backend"] for a in attempts] == ["cupy", "cupy"]
    assert [a["status"] for a in attempts] == ["memory"] * (len(attempts) - 1) + ["completed"]
    np.testing.assert_allclose(job.run().I_analyzed, cpu.I_analyzed, atol=2e-11, rtol=1e-11)


@pytest.mark.gpu
def test_actual_cuda_cap_strict_and_automatic_routes(monkeypatch):
    pytest.importorskip("cupy")
    if "cupy" not in xrd.available_backends():
        pytest.skip("CUDA device unavailable")
    texture = xrd.Texture.powder_2d(method="fourier_bessel")
    ex = xrd.Experiment.powder_rays(np.tile(_rays(), (512, 1)), f0_mode="as_tabulated")
    reference = _trial(texture, experiment=ex).run()
    monkeypatch.setenv("NRSS_XRD_CUDA_BUDGET_MIB", "1")
    with pytest.raises(PowderMemoryError, match="VRAM allowance"):
        _trial(texture, backend="cupy", experiment=ex).run()
    job = _trial(texture, backend="auto", experiment=ex)
    observed = job.run()
    np.testing.assert_allclose(observed.I_analyzed, reference.I_analyzed, rtol=2e-12, atol=2e-12)
    diagnostics = job.scattering_data.provenance["powder_2d"]
    assert diagnostics["executed_backend"] == "numpy"
    assert diagnostics["selected_methods"] == ["fourier_bessel"]
    assert [a["status"] for a in diagnostics["attempts"]] == ["memory", "completed"]


def test_portable_selection_profile_readback_and_rollback(monkeypatch, tmp_path):
    from NRSS_XRD import _powder_policy as policy
    from NRSS_XRD.backends import resolve_backend

    backend = resolve_backend("numpy")
    route = tmp_path / "powder-profile.json"
    monkeypatch.setenv("NRSS_XRD_POWDER_PROFILE", str(route))
    monkeypatch.delenv("NRSS_XRD_BORN_AUTO", raising=False)
    rates = {"direct": [100.] * 6, "fourier_bessel": [100.] * 6, "split_fft": [1.] * 6}
    profile = policy.profile_record(backend, rates, "0" * 64)
    policy.activate_profile(route, profile, backend, lambda values: values == rates)
    job = _trial(xrd.Texture.powder_2d())
    profiled = job.run()
    info = job.scattering_data.provenance["powder_2d"]
    assert info["cost_model"] == "validated-profile"
    assert info["selected_methods"] == ["split_fft"]
    before = route.read_bytes()
    reads = iter([True, False])
    with pytest.raises(ValueError, match="published verification"):
        policy.activate_profile(route, policy.profile_record(backend, rates, "1" * 64), backend, lambda _: next(reads))
    assert route.read_bytes() == before
    # A correct checksum still cannot authorize rates for a changed runtime.
    monkeypatch.setenv("OMP_NUM_THREADS", "987")
    _, source = policy.selected_coefficients(backend)
    assert source == "stale-or-invalid-profile"
    route.write_text("{}")
    assert policy.selected_coefficients(backend)[1] == "stale-or-invalid-profile"
    monkeypatch.setenv("NRSS_XRD_BORN_AUTO", "0")
    direct = job.run()
    info = job.scattering_data.provenance["powder_2d"]
    assert info["cost_model"] == "disabled-direct"
    assert info["selected_methods"] == ["direct"]
    np.testing.assert_allclose(direct.I_analyzed, profiled.I_analyzed, atol=2e-12, rtol=2e-12)


@pytest.mark.gpu
def test_cupy_bounded_phase_fallback(monkeypatch):
    pytest.importorskip("cupy")
    if "cupy" not in xrd.available_backends():
        pytest.skip("CUDA device unavailable")
    from NRSS_XRD import _powder_spin as spin

    def unavailable(*args):
        raise ImportError("no runtime compiler")

    monkeypatch.setattr(spin, "_grouped_phase_kernel", unavailable)
    for method, anisotropic in (("direct", True), ("split_fft", False)):
        texture = xrd.Texture.powder_2d(base=_outer(), axis=[.2, 1, 3], method=method)
        reference = _trial(texture, anisotropic=anisotropic).run()
        job = _trial(texture, backend="cupy", anisotropic=anisotropic, options={"workspace_bytes": 340000})
        observed = job.run()
        info = job.scattering_data.provenance["powder_2d"]
        assert set(info["numerical_kernels"]) == {"cupy-streamed-phase"}
        np.testing.assert_allclose(observed.I_analyzed, reference.I_analyzed, atol=2e-12, rtol=2e-12)
