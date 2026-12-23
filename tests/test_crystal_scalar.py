"""CIF expansion, signed reflections and scalar form factors."""

import numpy as np
import pytest

from NRSS_XRD import Crystal, Diffraction, Experiment, Material, OpticalConstants, atomic_f0, select_reflections
from NRSS_XRD.conventions import HC_EV_A


CIF = """data_small
_cell_length_a 4
_cell_length_b 5
_cell_length_c 6
_cell_angle_alpha 90
_cell_angle_beta 100
_cell_angle_gamma 90
{group}
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
{sites}
"""


def make_cif(tmp_path, group, sites):
    path = tmp_path / "small.cif"
    path.write_text(CIF.format(group=group, sites=sites))
    return path


def test_cif_oblique_and_unwrapped_p1(tmp_path):
    path = make_cif(tmp_path, "_space_group_name_H-M_alt 'P 1'", "C1 C -0.1 1.2 0.4 0.7")
    crystal = Crystal.from_file(path, symmetry="p1")
    np.testing.assert_allclose(crystal.fractional, [[-0.1, 1.2, 0.4]], atol=1e-14)
    assert crystal.occupancy[0] == 0.7
    assert crystal.provenance.expansion[0].parent_id == "C1"
    assert crystal.provenance.operations == ("x,y,z",)
    matrix = np.array([[4, 0, 6 * np.cos(np.deg2rad(100))], [0, 5, 0], [0, 0, 6 * np.sin(np.deg2rad(100))]])
    np.testing.assert_allclose(crystal.cell_A, matrix, atol=1e-14)


def test_cif_special_position_and_double_expansion_guard(tmp_path):
    path = make_cif(tmp_path, "_space_group_name_H-M_alt 'P -1'", "C1 C 0 0 0 1\nC2 C 0.2 0.3 0.4 0.4")
    crystal = Crystal.from_cif(path)
    assert crystal.site_ids == ("C1", "C2", "C2@2")
    assert crystal.provenance.expansion[0].equivalent_operations == ("-x,-y,-z",)
    np.testing.assert_allclose(crystal.fractional[-1], [-0.2, -0.3, -0.4])
    with pytest.raises(ValueError, match="double expansion"):
        Crystal.from_cif(path, symmetry="p1")
    path.write_text(path.read_text() + "\nC3 C 0.8 0.7 0.6 0.4\n")
    with pytest.raises(ValueError, match="C2.*C3.*overlap"):
        Crystal.from_cif(path)


def test_cif_rejects_inconsistent_setting(tmp_path):
    group = "_space_group_name_H-M_alt 'P -1'\nloop_\n_space_group_symop_operation_xyz\n'x,y,z'"
    path = make_cif(tmp_path, group, "C1 C 0 0 0 1")
    with pytest.raises(ValueError, match="operations disagree"):
        Crystal.from_cif(path)


def test_indices_signed_and_tensor_allowed_at_scalar_absence(tmp_path):
    path = make_cif(
        tmp_path, "_space_group_name_H-M_alt 'P 1 21 1'",
        "C1 C 0 0 0 1",
    )
    crystal = Crystal.from_cif(path)
    threshold = HC_EV_A / 10
    table = select_reflections(crystal, [threshold * 0.99, threshold], support_Ainv=0.03)
    for sign in (-1, 1):
        selected, = np.flatnonzero((table.hkl == [0, sign, 0]).all(axis=1))
        assert table.scalar_absent[selected]
        assert table.multiplicity[selected] == 1
        assert table.d_A[selected] == pytest.approx(5)
        np.testing.assert_array_equal(table.supported[:, selected], [True, True])
        np.testing.assert_array_equal(table.center_accessible[:, selected], [False, True])
    tensors = np.eye(3, dtype=complex)
    tensors[0, 1] = tensors[1, 0] = 0.15 - 0.2j
    sim = Diffraction(
        crystal, {1: Material(1, "tensor", OpticalConstants.constant(tensors))},
        {site: 1 for site in crystal.site_ids}, {"Energies": [threshold]},
        experiment=Experiment.structure_factors([[0, -1, 0], [0, 1, 0]]),
    )
    result = sim.run()
    np.testing.assert_allclose(result.F_crystal.values[0, :, 0, 1], [0.3 - 0.4j] * 2, atol=1e-14)
    np.testing.assert_allclose(result.F_crystal.values[0, :, 0, 0], 0, atol=1e-14)


def test_scalar_signed_displacement_and_origin():
    positions = np.array([[0.1, 0.2, 0], [1.7, -0.2, 0.4]])
    occupancy = [0.9, 0.21]
    u = np.repeat(np.eye(3)[None, :, :], 2, axis=0)
    u[0] *= 0.03
    u[1] = [[0.13, 0.04, 0], [0.04, 0.09, 0], [0, 0, 0.02]]
    q = np.array([[0.3, 0.2, -0.7], [-0.3, -0.2, 0.7]])
    factors = [1.5 - 1j, 0.7 - 5j]

    def evaluate(crystal):
        return Diffraction(
            crystal, {i: Material(i, str(i), OpticalConstants.constant(factors[i - 1])) for i in (1, 2)},
            {"a": 1, "b": 2}, {"Energies": [2830]}, experiment=Experiment.at_q(q),
        ).run().F_scalar.values[0]

    expected = [
        sum(o * np.exp(-0.5 * vector @ ui @ vector - 1j * vector @ r) * f
            for r, o, ui, f in zip(positions, occupancy, u, factors, strict=True))
        for vector in q
    ]
    kw = {"site_ids": ["a", "b"], "occupancy": occupancy}
    np.testing.assert_allclose(evaluate(Crystal(positions, displacement_A2=u, **kw)), expected, atol=1e-14)
    shift = np.array([0.13, 0.25, 0.6])
    np.testing.assert_allclose(
        evaluate(Crystal(positions + shift, displacement_A2=u, **kw)),
        expected * np.exp(-1j * (q @ shift)), atol=1e-14,
    )
    isotropic = Crystal(positions, B_iso_A2=np.array([0, 0.03]) * 8 * np.pi**2)
    np.testing.assert_allclose(isotropic.displacement_A2[:, 0, 0], [0, 0.03])


def test_scalar_f0_total_correction_and_replay():
    crystal = Crystal([[0., 0., 0.]], elements=["C"])
    q = [[0, 0, 0], [3, 0, 0]]
    f0 = atomic_f0("C", [0, 3])
    assert abs(f0[0] - 6) < 0.01
    assert f0[1] < f0[0]
    for kind, reference in [
        ("forward_total", f0 - f0[0]),
        ("anomalous_correction", f0),
        ("custom", np.zeros(2)),
    ]:
        optics = OpticalConstants([2830], [1 - 2j], kind=kind)
        sim = Diffraction(
            crystal, {1: Material(1, "only", optics)}, {crystal.site_ids[0]: 1},
            {"Energies": [2830]}, experiment=Experiment.at_q(q),
        )
        np.testing.assert_allclose(sim.run().F_scalar, [1 - 2j + reference])
        sim.experiment = Experiment.at_q(q, f0_mode="as_tabulated")
        np.testing.assert_allclose(sim.run().F_scalar, [[1 - 2j, 1 - 2j]])
