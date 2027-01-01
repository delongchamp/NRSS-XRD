import numpy as np
import pytest

from NRSS_XRD import (
    ConnectedTermination, Crystal, Diffraction, Experiment, FiniteDomain,
    Material, OpticalConstants, SiteMap, read_run_config, select_reflections,
)


def test_cif_mates_keep_source_and_frames_across_cuts(tmp_path):
    cif = tmp_path / "screw.cif"
    cif.write_text("""data_screw
_cell_length_a 8
_cell_length_b 9
_cell_length_c 10
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'P 1 21 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_B_iso_or_equiv
S1 S 0.1 0.2 0.3 0.8 0.1
""")
    parent = Crystal.from_cif(cif)
    first, second = parent.site_ids
    groups = {"a": [first], "b": [second]}
    zero = (0, 0, 0)
    cut = ConnectedTermination("forward", groups, {"a": zero, "b": (2, 0, 0)}).apply(parent)
    restored = ConnectedTermination("back", groups, {"a": zero, "b": (-2, 0, 0)}).apply(cut)
    np.testing.assert_allclose(restored.fractional, parent.fractional, atol=2e-16)
    assert cut.fractional[1, 0] > 1
    np.testing.assert_array_equal(cut.occupancy, parent.occupancy)
    np.testing.assert_array_equal(cut.displacement_A2, parent.displacement_A2)
    q = np.array([[0.2, 0.3, 0.4], [-0.2, -0.3, -0.4]])
    factors = np.array([[2, .3j, .2], [.3j, 3, -.1j], [.2, -.1j, 4]], complex)
    frame = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    screw = np.diag([-1, 1, -1])
    rotated = frame @ factors @ frame.T
    expected_tensors = np.stack([rotated, screw @ rotated @ screw])
    experiment = Experiment.at_q(q, f0_mode="as_tabulated", apply_displacements=False)
    materials = {1: Material(1, "S", OpticalConstants.constant(factors))}
    assignments = SiteMap({first: 1, second: 1}, frames={first: frame, second: frame})
    sim = Diffraction(cut, materials, assignments, {"Energies": [2477.6]}, experiment=experiment)
    actual = sim.run().F_crystal.isel(scan=0)
    expected = np.einsum("rs,s,sij->rij", np.exp(-1j * q @ cut.positions_A.T),
                         parent.occupancy, expected_tensors)
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    parent_table = select_reflections(parent, 2477.6)
    cut_table = select_reflections(cut, 2477.6)
    assert parent_table.scalar_absent.any()
    for field in ("hkl", "scalar_absent", "multiplicity"):
        np.testing.assert_array_equal(getattr(parent_table, field), getattr(cut_table, field))

    plan = sim.prepare()
    sim.crystal = ConnectedTermination("audit", groups, {"a": zero, "b": zero}).apply(cut)
    sim.run()
    path = tmp_path / "run.json"
    sim.write_run_config(path)
    metadata = read_run_config(path)
    assert metadata["structure_source_sha256"] == parent.provenance.source_sha256
    assert metadata["site_ids"] == list(parent.site_ids)
    assert metadata["phase_cache"]["reused"]
    history = metadata["structure_transformations"]
    assert [step["name"] for step in history] == ["forward", "audit"]
    assert history[0]["groups"][1] == ["b", [second], [2, 0, 0]]
    assert plan.run().provenance["structure_transformations"] == [history[0]]

    special = tmp_path / "special.cif"
    special.write_text(cif.read_text().replace("P 1 21 1", "P 1 2 1").replace("0.1 0.2 0.3", "0 0.2 0"))
    fixed = Crystal.from_cif(special)
    shifted = ConnectedTermination("special", {"a": fixed.site_ids}, {"a": (1, 0, 0)}).apply(fixed)
    invalid = Diffraction(shifted, materials, {fixed.site_ids[0]: 1},
                          {"Energies": [2477.6]}, experiment=experiment)
    with pytest.raises(ValueError, match="violates stabilizer"):
        invalid.prepare()


@pytest.mark.parametrize("move", [0, 1])
@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_signed_complex_amplitude_from_actual_cuts(move, backend):
    cell = np.diag([8., 7., 7.])
    frac = np.array([[.1, .1, .2], [.25, .2, .3], [.6, .5, .3], [.75, .6, .4]])
    ids = ["C1", "S1", "C2", "S2"]
    parent = Crystal(frac, cell=cell, fractional=True, site_ids=ids)
    groups = {"first": ids[:2], "second": ids[2:]}
    cut = ConnectedTermination(str(move), groups, {"first": (0, 0, 0), "second": (move, 0, 0)}).apply(parent)
    np.testing.assert_array_equal(parent.fractional, frac)
    h = np.linspace(.65, 1.35, 151)
    orders = np.r_[h, -h, 2.]
    q = np.outer(orders, [2*np.pi/8, 0., 0.])
    factors = np.array([6-.1j, 13-.5j] * 2)
    materials = {i: Material(i, ids[i-1], OpticalConstants.constant(factors[i-1])) for i in (1, 2)}
    experiment = Experiment.at_q(q, domain=FiniteDomain((4, 1, 1), cell), f0_mode="as_tabulated")
    sim = Diffraction(cut, materials, dict(zip(ids, [1, 2, 1, 2], strict=True)),
                      {"Energies": [2477.6]}, experiment=experiment, backend=backend)
    data = sim.run().isel(scan=0)
    motif = frac[:, 0] + np.array([0, 0, move, move])
    repeats = np.arange(4)
    full = (repeats[:, None] + motif).ravel()
    expected = np.exp(-2j * np.pi * np.outer(orders, full)) @ np.tile(factors, 4)
    np.testing.assert_allclose(data.F_scalar, expected, rtol=2e-12, atol=1e-11)
    np.testing.assert_allclose(data.I_raw, abs(expected)**2, rtol=2e-12, atol=1e-10)
    assert float(data.I_raw[75]) < 1e-22
    assert float(data.I_raw[-1]) > 100
    reversed_motif = np.exp(2j * np.pi * np.outer(orders, motif)) @ factors
    repeated = np.exp(-2j * np.pi * np.outer(orders, repeats)).sum(axis=1)
    correct_motif = np.exp(-2j * np.pi * np.outer(orders, motif)) @ factors
    assert abs(abs(reversed_motif[65]*repeated[65])**2 - abs(expected[65])**2) > 1
    wrong_repeat = correct_motif * repeated.conj()
    np.testing.assert_allclose(abs(wrong_repeat)**2, data.I_raw, rtol=2e-12, atol=1e-10)
    assert abs(wrong_repeat[65] - expected[65]) > 1
