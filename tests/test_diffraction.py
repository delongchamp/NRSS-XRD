"""Exercise public construction, mutation, native execution and serialization."""

import json
import subprocess
import sys

import numpy as np
import pytest

from NRSS_XRD import (
    Beam,
    Crystal,
    Diffraction,
    Experiment,
    Material,
    OpticalConstants,
    known_backends,
    read_netcdf,
    read_run_config,
    select_energy,
)
from NRSS_XRD.results import write_netcdf
from NRSS_XRD.qualification import activate_contractions, restore_contractions


def dimer(energies=(2830,), backend="numpy", **kwargs):
    return Diffraction(
        Crystal.from_arrays([[0, 0, 0], [np.pi / 2, 0, 0]], site_ids=["a", "b"]),
        {
            1: Material(1, "real", OpticalConstants.constant(1)),
            2: Material(2, "edge", OpticalConstants([2828, 2832], [0.5j, 1.5j])),
        },
        {"a": 1, "b": 2},
        {"Energies": energies},
        experiment=Experiment.at_q([[1, 0, 0], [-1, 0, 0]]),
        backend=backend,
        **kwargs,
    )


def test_facade_lifecycle():
    sim = dimer()
    assert sim.validate_all()
    prepared = sim.prepare()
    assert sim.prepare() is prepared
    assert not sim.simulated
    with pytest.raises(RuntimeError, match=r"run\(\)"):
        sim.scattering_to_xarray()
    first = sim.run()
    np.testing.assert_allclose(first.F_scalar, [[2, 0]], atol=1e-14)
    assert sim.simulated
    sim.Energies = [2831, 2829, 2831]
    assert not sim.simulated
    result = sim.run()
    reference = dimer([2831, 2829, 2831]).run()
    np.testing.assert_array_equal(result.I_raw, reference.I_raw)
    np.testing.assert_array_equal(result.energy_eV, [2831, 2829, 2831])
    np.testing.assert_allclose(prepared.run().native["F_scalar"], [[2, 0]], atol=1e-14)
    captured = sim.prepare()
    sim.release_runtime()
    assert sim.prepare() is captured
    sim.release_runtime(preserve_cache=False)
    assert sim.prepare() is not captured
    np.testing.assert_array_equal(sim.run().I_raw, result.I_raw)


def test_qualified_dispatch_and_interrupted_activation(tmp_path):
    registry = tmp_path / "recipes.json"
    q = [[1., 0., 0.], [-1., 0., 0.]]
    crystal = Crystal([[0., 0., 0.]])
    material = Material(1, "tensor", OpticalConstants.constant(np.eye(3)))

    def solve(path, rays=q, contraction="auto"):
        return Diffraction(crystal, {1: material}, {crystal.site_ids[0]: 1}, {"Energies": [2830.]},
                           experiment=Experiment.at_q(rays),
                           backend_options={"recipe_registry": path, "contraction": contraction}).run(return_xarray=False)

    baseline = solve(registry)
    scope = baseline.provenance["recipe_scope"]
    assert baseline.provenance["contraction_selected"] == "einsum"

    def verify(staged):
        picked = solve(staged)
        assert picked.provenance["contraction_selected"] == "matmul"
        np.testing.assert_allclose(picked.native["F_crystal"], baseline.native["F_crystal"])
        assert solve(registry).provenance["contraction_selected"] == "einsum"

    activate_contractions(registry, [scope], {"test": "accepted"}, verify)
    published = registry.read_bytes()
    assert solve(registry).provenance["contraction_selected"] == "matmul"
    assert solve(registry, q[:1]).provenance["contraction_selected"] == "einsum"
    assert solve(registry, contraction="einsum").provenance["contraction_selected"] == "einsum"
    held_out = solve(registry, q[:1]).provenance["recipe_scope"]

    def interrupted(staged):
        assert solve(staged, q[:1]).provenance["contraction_selected"] == "matmul"
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        activate_contractions(registry, [held_out], {"test": "interrupted"}, interrupted)
    assert registry.read_bytes() == published
    restore_contractions(registry)
    assert solve(registry).provenance["contraction_selected"] == "einsum"
    registry.write_text("broken JSON")
    assert solve(registry).provenance["contraction_selected"] == "einsum"


def test_backend_failed_mutations_preserve_last_result():
    sim = dimer()
    native = sim.run(return_xarray=False)
    for attribute, bad, field in [
        ("Energies", [2800], "Energies.*site"),
        ("EAngleRotation", [0, 0, 10], "EAngleRotation"),
        ("backend", "wrong", "backend"),
        ("backend_options", {"precision": "unknown"}, "precision"),
        ("assignments", {"a": 1}, "missing sites.*b"),
    ]:
        with pytest.raises(ValueError, match=field):
            setattr(sim, attribute, bad)
        assert sim.scattering_data is native
    with pytest.raises(ValueError, match="transverse"):
        Beam(k_in=(0, 0, 1), polarization=(1, 0, 1))
    with pytest.raises(ValueError, match="reciprocal unit"):
        Experiment.at_q([1, 0, 0], unit="cm^-1")
    assert known_backends() == ("numpy", "cupy")


def test_backend_cpu_when_cupy_cannot_import():
    code = """
import sys
sys.modules['cupy'] = None
from NRSS_XRD import available_backends, get_backend_info
assert available_backends() == ('numpy',)
try:
    get_backend_info('cupy')
except RuntimeError as exc:
    assert 'CuPy wheel' in str(exc)
else:
    raise AssertionError('Expected a runtime error')
"""
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.gpu
def test_backend_native_cuda_dimer():
    import cupy as cp

    for precision, tolerance in [("double", 1e-13), ("single", 1e-6)]:
        expected = dimer().run()
        sim = dimer(backend="cupy", backend_options={"device": 0, "precision": precision})
        run = sim.run(return_xarray=False)
        assert isinstance(run.native["F_scalar"], cp.ndarray)
        assert run.native["F_scalar"].device.id == 0
        assert run.native["F_scalar"].dtype == (cp.complex128 if precision == "double" else cp.complex64)
        np.testing.assert_allclose(run.to_xarray().F_scalar, expected.F_scalar, rtol=tolerance, atol=tolerance)
        np.testing.assert_allclose(run.to_xarray().I_raw, expected.I_raw, rtol=tolerance, atol=tolerance)
        assert sim.backend_timings["solve"] > 0


@pytest.mark.gpu
@pytest.mark.parametrize("contraction", ("einsum", "matmul"))
def test_gpu_direct_resident_inputs_and_partial_tiles(monkeypatch, contraction):
    import cupy as cp

    rng = np.random.default_rng(970)
    count = 11
    positions = rng.uniform(-9, 9, (count, 3))
    occupancy = rng.uniform(0.35, 1., count)
    b_iso = np.linspace(0.05, 0.15, count)
    material = {1: Material(1, "host", OpticalConstants([2810, 2830], [2.0 + 0.3j, 2.4 - 0.1j])),
                2: Material(2, "edge", OpticalConstants.constant(-1.5 + 0.1j))}
    crystal = Crystal(positions, occupancy=occupancy, B_iso_A2=b_iso)
    assignment = {site: 1 + i % 2 for i, site in enumerate(crystal.site_ids)}
    energies = [2810, 2830, 2810]
    randomized = rng.uniform(-1, 1, (8, 3))
    rays = np.concatenate([randomized, -randomized, [[0., 0., 0.]]])
    per_site = np.where(np.arange(count)[None, :] % 2, -1.5 + 0.1j, np.array([2 + 0.3j, 2.4 - 0.1j, 2 + 0.3j])[:, None])
    workspace = 8 * (64 * count + len(energies) * 16)
    sim = Diffraction(crystal, material, assignment, {"Energies": energies}, experiment=Experiment.at_q(rays),
                     backend="cupy", backend_options={"workspace_bytes": workspace, "phase_cache": False,
                                                       "contraction": contraction})
    prepared = sim.prepare()
    warm_asarray = cp.asarray

    def check_residency(values, *args, **kwargs):
        assert not isinstance(values, np.ndarray), "a prepared direct solve uploaded a host array"
        return warm_asarray(values, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(cp, "asarray", check_residency)
        first = prepared.run().native["F_scalar"]
        second = prepared.run().native["F_scalar"]
    phase = np.exp(-1j * rays @ positions.T - (rays**2).sum(axis=1)[:, None] * b_iso / (16 * np.pi**2))
    oracle = per_site @ (occupancy * phase).T
    assert isinstance(first, cp.ndarray) and first.shape == (3, 17)
    np.testing.assert_allclose(cp.asnumpy(first), oracle, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(cp.asnumpy(first), cp.asnumpy(second))
    with pytest.raises(ValueError, match="shape"):
        Experiment.at_q(np.empty((0, 3)))


def test_results_roundtrip(tmp_path):
    import xarray as xr

    sim = dimer([2830, 2829, 2830])
    result = sim.run()
    path = tmp_path / "run.nc"
    config_path = tmp_path / "run.json"
    sim.to_netcdf(path)
    sim.write_run_config(config_path)
    xr.testing.assert_identical(result, read_netcdf(path))
    config = read_run_config(config_path)
    assert config["energy_eV"] == [2830, 2829, 2830]
    assert config["backend"]["backend"] == "numpy"
    bad_config = json.loads(config_path.read_text())
    bad_config["payload"]["energy_eV"][0] += 1
    config_path.write_text(json.dumps(bad_config))
    with pytest.raises(ValueError, match="checksum"):
        read_run_config(config_path)
    with pytest.raises(ValueError, match="repeats"):
        select_energy(result, 2830)
    assert select_energy(dimer().run(), 2830).energy_eV == 2830


def test_results_asymmetric_detector_complex_channels_and_masks(tmp_path):
    import xarray as xr

    dims = ("scan", "v", "u")
    values = np.arange(12, dtype=np.float64).reshape(2, 2, 3)
    dataset = xr.Dataset(
        {
            "J": (dims, values - 1j * values[::-1]),
            "I_raw": (dims, values**2),
            "I_norm": (dims, values**2 / 121),
            "I_integrated": (("scan",), (values**2).sum(axis=(1, 2))),
            "valid": (dims, values != 9),
            "support": (dims, values > 0),
            "weights": (("scan",), [0.1, 0.9]),
        },
        coords={"v": [10, 14], "u": [2, 6, 7], "energy_eV": ("scan", [2830., 2830.])},
    )
    path = tmp_path / "asymmetric.nc"
    write_netcdf(dataset, path)
    xr.testing.assert_identical(dataset, read_netcdf(path))
