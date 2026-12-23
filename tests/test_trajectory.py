import numpy as np
import pytest

from NRSS_XRD import Crystal, read_molecular_frames


POSITIONS = np.array([[1.0, 2.0, 3.0], [3.4, 2.5, 2.0]])
BOX = [[12.0, 0, 0], [2.2, 12.1, 0], [0.4, 1.2, 13.3]]
MOL = """dimer
  NRSS              3D

  2  1  0  0  0  0  0  0  0  0999 V2000
    1.0000    2.0000    3.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    3.4000    2.5000    2.0000 S   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
M  END
"""


def test_trajectory_standalone_files(tmp_path):
    ase = pytest.importorskip("ase")
    from ase.io import write

    first = ase.Atoms("CS", positions=POSITIONS, cell=BOX, pbc=True)
    first.new_array("site_id", np.array(["carbon", "sulfur"]))
    first.info["time_ps"] = 1.25
    second = first.copy()
    second.positions += 0.5
    second.cell *= 1.25
    second.info["time_ps"] = 2.5
    for suffix, fmt in [("gro", "gromacs"), ("pdb", "proteindatabank"), ("xyz", "xyz")]:
        destination = tmp_path / f"dimer.{suffix}"
        write(destination, first, format=fmt)
        actual, = read_molecular_frames(destination)
        np.testing.assert_allclose(actual.crystal.positions_A, POSITIONS, atol=0.006)
        assert actual.crystal.elements == ("C", "S")
        if suffix == "xyz":
            assert actual.simulation_cell_A is None
        else:
            np.testing.assert_allclose(actual.simulation_cell_A, np.asarray(BOX).T, atol=0.003)

    extended = tmp_path / "dimer.extxyz"
    write(extended, [first, second], format="extxyz")
    frames = list(read_molecular_frames(extended))
    assert [frame.time_ps for frame in frames] == [1.25, 2.5]
    assert all(frame.crystal.site_ids == ("carbon", "sulfur") for frame in frames)
    np.testing.assert_allclose(frames[1].simulation_cell_A, np.asarray(BOX).T * 1.25)
    assert not frames[1].crystal.positions_A.flags.writeable
    np.testing.assert_allclose(Crystal.from_file(extended, frame=1).positions_A, POSITIONS + 0.5)
    with pytest.raises(ValueError, match="no molecular frame"):
        Crystal.from_file(extended, frame=2)


def test_trajectory_sd_coordinates(tmp_path):
    pytest.importorskip("ase")
    mol = tmp_path / "dimer.mol"
    mol.write_text(MOL)
    np.testing.assert_allclose(Crystal.from_file(mol).positions_A, POSITIONS)
    sdf = tmp_path / "dimer.sdf"
    sdf.write_text((MOL + "$$$$\n") * 2)
    snapshots = list(read_molecular_frames(sdf))
    assert [frame.index for frame in snapshots] == [0, 1]
    np.testing.assert_allclose(snapshots[1].crystal.positions_A, POSITIONS)
    mol.write_text(MOL.replace("3D", "2D"))
    with pytest.raises(ValueError, match="three-dimensional"):
        Crystal.from_file(mol)


def test_trajectory_topology_and_variable_box(tmp_path):
    ase = pytest.importorskip("ase")
    mda = pytest.importorskip("MDAnalysis")
    from ase.io import write

    first = ase.Atoms("CS", positions=POSITIONS, cell=BOX, pbc=True)
    topology = tmp_path / "dimer.pdb"
    write(topology, first, format="proteindatabank")
    topology.write_text(topology.read_text().replace("ENDMDL", "ENDMDL\nCONECT    1    2"))
    trajectory = tmp_path / "dimer.xtc"
    universe = mda.Universe(str(topology))
    with mda.Writer(str(trajectory), n_atoms=2) as writer:
        for index in range(3):
            scale = 1 + index * 0.25
            positions = POSITIONS + index * 0.1
            if index == 1:
                positions[1] += first.cell[0] * scale
            universe.atoms.positions = positions
            dimensions = first.cell.cellpar()
            dimensions[:3] *= scale
            universe.dimensions = dimensions
            universe.trajectory.ts.time = index * 2.5
            writer.write(universe.atoms)
    frames = list(read_molecular_frames(trajectory, topology=topology, frame_slice=slice(0, None, 2)))
    assert [frame.index for frame in frames] == [0, 2]
    assert [frame.time_ps for frame in frames] == [0, 5]
    assert all(frame.pbc == (True, True, True) for frame in frames)
    assert frames[0].crystal.elements == frames[1].crystal.elements == ("C", "S")
    assert frames[0].crystal.site_ids == frames[1].crystal.site_ids
    np.testing.assert_allclose(frames[0].crystal.positions_A, Crystal.from_file(topology).positions_A, atol=0.01)
    np.testing.assert_allclose(frames[1].simulation_cell_A, np.asarray(BOX).T * 1.5, atol=1e-5)
    np.testing.assert_allclose(Crystal.from_file(trajectory, topology=topology, frame=2).positions_A, POSITIONS + 0.2, atol=0.01)
    unwrapped, = read_molecular_frames(trajectory, topology=topology, frame_slice=slice(1, 2), unwrap=True)
    assert unwrapped.unwrapped
    np.testing.assert_allclose(unwrapped.crystal.positions_A, POSITIONS + 0.1, atol=0.01)
