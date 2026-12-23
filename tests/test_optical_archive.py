"""Optical archive, coverage and safe assignment controls."""


import numpy as np
import pytest

from NRSS_XRD import (
    Crystal, Diffraction, EnergySchedule, Experiment, Material, OpticalConstants, SiteMap,
    copy_archive, write_archive, write_legacy_view,
)
from NRSS_XRD.conventions import rotation


def test_archive_named_variants_and_response_shapes(tmp_path):
    native = [1., 2., 3., 4.]
    scalar = OpticalConstants(native, [1 - 2j, 2 - 3j, 3 - 4j, 4 - 5j], metadata={"element": "S"})
    paper = {"citation": "synthetic", "source_notes": ["zero calibration"]}
    uniaxial = OpticalConstants.from_nrss_dict({e: [0.1, 0.02, 0.08, 0.01] for e in native})
    principal = OpticalConstants(native, np.tile(np.diag([1, 6, 4 - 2j]), (4, 1, 1)), metadata={"representation": "principal"})
    tensor = np.array([[3, 2 - 1j, 1], [2 - 1j, 4, 4j], [1, 4j, 6]])
    full = OpticalConstants(native, np.tile(tensor, (4, 1, 1)), metadata={"reference_axes": "chemical frame"})
    variants = {"test": {"scalar": scalar, "uniaxial": uniaxial, "principal": principal, "full": full}, "control": {"scalar": scalar}}
    path = tmp_path / "optics.h5"
    write_archive(path, variants, material="test material", default_variant="test", provenance=paper)
    for response, original in variants["test"].items():
        recovered = OpticalConstants.from_hdf5(path, response=response)
        np.testing.assert_allclose(recovered.factors, original.factors, atol=1e-14)
        np.testing.assert_array_equal(recovered.energy_eV, native)
        assert recovered.metadata["response"] == response
        assert recovered.metadata["variant"] == "test"
    assert OpticalConstants.from_hdf5(path, variant="control").metadata["response"] == "scalar"
    with pytest.raises(ValueError, match="choose a valid response"):
        OpticalConstants.from_hdf5(path)
    copied = tmp_path / "copy.h5"
    copy_archive(path, copied)
    assert path.read_bytes() == copied.read_bytes()


def test_archive_legacy_windows_and_axis(tmp_path):
    import h5py

    path = tmp_path / "v1.oc"
    with h5py.File(path, "w") as original:
        original.attrs.update(schema="oc_from_gromacs", default_variant="vinyl")
        group = original.create_group("variants/vinyl")
        group["export_intervals_eV"] = [[281., 324.]]
        view = group.create_group("dielectric_function")
        view["energy"] = [10., 281., 300., 324., 500000.]
        view["delta"] = np.tile([0.123, 0.3, 0.2], (5, 1))
        view["beta"] = np.tile([0.007, 0.01, 0.02], (5, 1))
        view["orientation_vector"] = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
        view["orientation_vector"].attrs["orientation_details"] = "vinyl C1–C3 chord"
        original["entry/dielectric_function"] = view
    optics = OpticalConstants.from_hdf5(path)
    assert optics.metadata["legacy_orientation_attrs"]["orientation_details"] == "vinyl C1–C3 chord"
    assert optics.to_nrss_dict([300])[300] == pytest.approx([0.3, 0.01, 0.2, 0.02])
    with pytest.raises(ValueError, match="outside live support"):
        optics.at([10])
    export = tmp_path / "selected.oc"
    write_legacy_view(export, optics)
    with h5py.File(export) as archive:
        group = archive["entry/dielectric_function"]
        np.testing.assert_array_equal(group["energy"][:], [281, 300, 324])
        np.testing.assert_array_equal(group["delta"][:, 0], [0.123] * 3)
        assert group["orientation_vector"].attrs["orientation_details"] == "vinyl C1–C3 chord"

    incompatible = OpticalConstants(
        [1., 3.], np.tile(np.diag([1., 2., 3.]), (2, 1, 1)), scope="bulk", quantity="index_decrement",
    )
    with pytest.raises(ValueError, match="discard tensor"):
        incompatible.to_nrss_dict()
    with pytest.raises(ValueError, match="discard tensor"):
        write_legacy_view(tmp_path / "lossy.oc", incompatible)


def test_coverage_mask_gap_offset_ulp_bandwidth_and_cap():
    optical = OpticalConstants(
        [1., 2., 3., 4., 5., 6., 7., 8.], np.arange(1, 9) + 0j,
        intervals_eV=[[2, 4], [5, 8]],
        valid_nodes=[False, True, False, True, True, True, True, True],
        energy_offset_eV=0.25,
    )
    selected = [6.4, np.nextafter(8.25, np.inf), 4.25, 6.4]
    np.testing.assert_allclose(optical.at(selected), [6.15, 8, 4, 6.15])
    for outside in [1.25, 3.25, 4.75, np.nextafter(np.nextafter(8.25, np.inf), np.inf)]:
        with pytest.raises(ValueError, match="outside live support"):
            optical.at(outside)
    schedule = EnergySchedule([6.25, 6.25], offset_eV=0.3, bandwidth_sigma_eV=0.1)
    values = schedule.preflight(optical, max_native_step_eV=1.0)
    np.testing.assert_allclose(values @ schedule.weights, [6.3, 6.3])
    assert schedule.weights @ (schedule.nodes_eV[0] - schedule.calibrated_eV[0])**2 == pytest.approx(0.01)
    with pytest.raises(ValueError, match="undersampled"):
        schedule.preflight(optical, max_native_step_eV=0.99)
    with pytest.raises(ValueError, match="outside live support"):
        EnergySchedule([8.25], bandwidth_sigma_eV=0.01).preflight(optical)


def test_bindings_two_sulfur_environments_and_shared_frames(tmp_path):
    crystal = Crystal([[0, 0, 0], [1, 0, 0], [2, 0, 0]], elements=["S"] * 3, site_ids=["S1", "S2", "S3"])
    first = np.diag([2 - 1j, 0, 0])
    second = np.diag([0, 0, 6 - 4j])
    registry = {
        1: Material(1, "thiophene", OpticalConstants.constant(first)),
        2: Material(2, "sulfide", OpticalConstants.constant(second)),
    }
    frames = {"S2": rotation([0, 0, 1], 90)}
    mapping = SiteMap({"S1": 1, "S2": 1, "S3": 2}, frames=frames)
    sim = Diffraction(crystal, registry, mapping, {"Energies": [2477]}, experiment=Experiment.at_q([0, 0, 0]))
    np.testing.assert_allclose(sim.run().F_crystal.values[0, 0], np.diag([2 - 1j, 2 - 1j, 6 - 4j]), atol=1e-14)
    path = tmp_path / "duplicate.yaml"
    path.write_text("S1: 1\nS1: 2\n")
    with pytest.raises(ValueError, match="duplicate assignment key 'S1'"):
        SiteMap.from_file(path)
    with pytest.raises(ValueError, match="S4"):
        SiteMap({"S1": 1}, frames={"S4": np.eye(3)})
    with pytest.raises(ValueError, match="S3.*bulk"):
        extra = Material(3, "bulk", OpticalConstants.from_nrss_dict({2477: [0.01, 0.002, 0.02, 0.001]}))
        Diffraction(
            crystal, registry | {3: extra}, {"S1": 1, "S2": 1, "S3": 3},
            {"Energies": [2477]}, experiment=Experiment.at_q([0, 0, 0]),
        )
