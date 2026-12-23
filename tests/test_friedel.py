"""Independent signed-phase and fixed-field checks for tracked populations."""

import numpy as np
import pytest

from NRSS_XRD import (
    Beam,
    Crystal,
    Diffraction,
    Experiment,
    Material,
    OpticalConstants,
    read_netcdf,
    read_run_config,
)


def tracked(hkl=(1, 0, 0), **kwargs):
    return Experiment.track_bragg(hkl, roll_zero_uvw=[0, 0, 1], **kwargs)


def dimer(experiment, *, p=1.0, backend="numpy", precision="double"):
    cell = Crystal(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]],
        cell=np.diag([8.0, 9.0, 10.0]),
        site_ids=["H", "a", "b"],
        occupancy=[1, p, 1 - p],
    )
    materials = {
        1: Material(1, "host", OpticalConstants.constant(1)),
        2: Material(2, "test ion", OpticalConstants([2400, 2500], [0.5j, 1j])),
    }
    return Diffraction(
        cell,
        materials,
        {"H": 1, "a": 2, "b": 2},
        {"Energies": [2400, 2500]},
        experiment=experiment,
        beam=Beam.grazing(1.6, "s"),
        backend=backend,
        backend_options={"precision": precision},
    )


def test_default_powers_then_normalization_and_round_trip(tmp_path):
    sim = dimer(tracked(normalize_at_eV=2400))
    captured = sim.prepare()
    ds = sim.run()
    np.testing.assert_array_equal(ds.friedel_sign, [1, -1])
    np.testing.assert_allclose(ds.friedel_probability, [0.5, 0.5])
    np.testing.assert_allclose(ds.F_scalar[:, 0], [[1.5, 0.5], [2, 0]], atol=1e-14)
    np.testing.assert_allclose(ds.I_signed[:, 0, :, 0], [[2.25, 0.25], [4, 0]], atol=1e-14)
    np.testing.assert_allclose(ds.I_raw[:, 0, 0], [1.25, 2])
    np.testing.assert_allclose(ds.I_norm[:, 0, 0], [1, 1.6])
    assert not np.allclose(ds.I_raw[:, 0, 0], abs(ds.F_scalar[:, 0].mean("friedel_sign")) ** 2)
    np.testing.assert_allclose(ds.I_analyzed_signed, abs(ds.J) ** 2)
    sim.to_netcdf(tmp_path / "pair.nc")
    sim.write_run_config(tmp_path / "settings.json")
    saved = read_netcdf(tmp_path / "pair.nc")
    for name in ("I_raw", "I_signed", "I_norm", "J", "sample_rotation", "friedel_probability"):
        assert saved[name].identical(ds[name])
    meta = read_run_config(tmp_path / "settings.json")["friedel"]
    assert meta["mode"] == "paired" and meta["weight"] == 0.5 and meta["hkl"] == [[1, 0, 0]]
    sim.experiment = tracked(friedel_weight=0.8)
    np.testing.assert_allclose(sim.run().I_raw[:, 0, 0], [1.85, 3.2])
    np.testing.assert_allclose(captured.run().native["I_raw"], ds.I_raw)
    assert sim.scattering_data.provenance["phase_cache"]["reused"]


def test_sign_order_and_distinct_families():
    requested = [[-1, 0, 0], [2, 0, 0], [1, 0, 0], [2, 0, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]]
    with pytest.warns(UserWarning, match="first occurrence"):
        paired = dimer(tracked(requested, friedel_weight=0.8)).run()
    assert paired.sizes["reflection"] == 4
    np.testing.assert_array_equal(paired.h, [-1, 2, 1, 1])
    np.testing.assert_array_equal(paired.k, [0, 0, 1, -1])
    np.testing.assert_allclose(paired.I_raw[1, 0, 0], 0.8)
    signed = dimer(tracked(requested, friedel_weight=None)).run()
    assert "friedel_sign" not in signed.dims
    assert signed.sizes["reflection"] == len(requested)
    np.testing.assert_allclose(signed.I_raw[1, :3, 0], [0, 2, 4], atol=1e-14)
    for exp in (Experiment.structure_factors([1, 0, 0]), Experiment.at_q([np.pi / 4, 0, 0])):
        result = dimer(exp).run()
        assert "friedel_sign" not in result.dims
        np.testing.assert_allclose(result.I_raw[1], [4])


@pytest.mark.parametrize("p", [0.0, 0.5, 0.75, 1.0])
def test_mirror_density_and_independent_grains(p):
    for w in (0.0, 0.2, 0.5, 1.0):
        result = dimer(tracked(friedel_weight=w), p=p).run()
        # At a quarter period the ion amplitudes have opposite signs.
        expected = w * (1 + (2 * p - 1)) ** 2 + (1 - w) * (1 - (2 * p - 1)) ** 2
        np.testing.assert_allclose(result.I_raw[1], expected, atol=1e-14)


@pytest.mark.parametrize("invalid", [True, -0.1, 1.1, [0.5], np.inf, np.nan, 1j, "yes"])
def test_bad_weights(invalid):
    with pytest.raises(ValueError, match="friedel_weight"):
        tracked(friedel_weight=invalid)


def test_inaccessible_pair_zero_reference_and_roll_datum():
    sim = dimer(tracked([[1, 0, 0], [4, 0, 0]], normalize_at_eV=2500))
    result = sim.run()
    assert not result.valid[:, 1].any() and np.isnan(result.I_signed[:, 1]).all()
    assert np.isnan(result.I_norm[:, 1]).all() and np.isfinite(result.F_crystal[:, 1]).all()
    # Zero reference power has no normalized counterpart.
    sim.update_material(Material(1, "host", OpticalConstants([2400, 2500], [1, 0])))
    sim.update_material(Material(2, "ion", OpticalConstants.constant(0)))
    assert np.isnan(sim.run().I_norm).all()
    sim.experiment = tracked([0, 0, 1])
    with pytest.raises(ValueError, match="parallel"):
        sim.prepare()


def tensor_scan(weight, *, backend="numpy", method="explicit", mixed=False):
    grid = np.arange(18) * 20
    experiment = tracked(
        [[1, 0, 0], [0, -1, 0]] if weight is not None else [[1, 0, 0], [-1, 0, 0], [0, -1, 0], [0, 1, 0]],
        friedel_weight=weight,
        roll_angles_deg=grid,
        roll_weights=1 + 0.7 * np.cos(np.deg2rad(grid)),
        roll_method=method,
        analyzer_weights=[0.3, 0.9],
        normalize_at_eV=2400,
    )
    crystal = Crystal([[1, 0, 0], [3, 1, 2]], cell=np.diag([8.0, 9.0, 10.0]), site_ids=["a", "b"])
    tensor = np.array([[1 - 2j, 0.5, 0.3j], [0.5, 0.8 - 1j, 0.2], [0.3j, 0.2, 0.2 - 0.3j]])
    materials = {
        1: Material(1, "host", OpticalConstants.constant(1)),
        2: Material(2, "tensor", OpticalConstants.constant(tensor)),
    }
    fields = np.array([[1, 0, 0], [0, 1j, 0]])
    beam = Beam(coherency=np.diag([0.4, 0.6, 0])) if mixed else Beam(fields=fields)
    sim = Diffraction(
        crystal,
        materials,
        {"a": 1, "b": 2},
        {"Energies": [2400, 2500]},
        experiment=experiment,
        beam=beam,
        backend=backend,
    )
    return sim.run(return_xarray=False)


@pytest.mark.parametrize("mixed", [False, True])
def test_fixed_field_and_tensor_projections(mixed):
    raw = tensor_scan(None, mixed=mixed).to_xarray()
    paired = tensor_scan(0.66, method="harmonic", mixed=mixed).to_xarray()
    assert paired.roll_method_used.item() == "harmonic"
    assert not np.allclose(raw.I_raw[:, ::2], raw.I_raw[:, 1::2])
    for name in ("I_analyzed", "I_raw", "I_from_mean_f"):
        plus, minus = raw[name].values[:, ::2], raw[name].values[:, 1::2]
        np.testing.assert_allclose(paired[name], 0.66 * plus + 0.34 * minus, atol=3e-14)
    np.testing.assert_allclose(paired.I_norm, paired.I_raw.values / paired.I_raw.values[0])
    np.testing.assert_allclose(paired.I_raw, (paired.I_analyzed * paired.analyzer_transmission).sum("analyzer"))
    for i in (0, 1):
        direct = raw.isel(reflection=slice(i, None, 2))
        member = paired.isel(friedel_sign=i)
        for name in ("F_crystal", "J_sp_mean", "q_xyz", "sample_rotation"):
            np.testing.assert_allclose(member[name], direct[name], atol=3e-14)
        np.testing.assert_allclose(member.I_signed, direct.I_raw, atol=3e-14)
        np.testing.assert_allclose(member.I_analyzed_signed, direct.I_analyzed, atol=3e-14)
        np.testing.assert_allclose(member.q_lab_xyz, direct.q_lab_xyz, atol=3e-14)


@pytest.mark.gpu
def test_pair_native_cuda():
    native = tensor_scan(0.66, backend="cupy", method="harmonic")
    cpu = tensor_scan(0.66).to_xarray()
    gpu = native.to_xarray()
    for key in ("I_raw", "I_signed", "I_analyzed", "I_norm", "J_mean"):
        assert hasattr(native.native[key], "__cuda_array_interface__")
        np.testing.assert_allclose(gpu[key], cpu[key], atol=1e-12, rtol=1e-12)
