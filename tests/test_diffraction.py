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
