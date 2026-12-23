"""Streaming molecular structures and topology-backed trajectories in Å."""

from dataclasses import dataclass
from io import StringIO
from itertools import islice
from pathlib import Path
import re

import numpy as np

from .conventions import frozen
from .crystal import Crystal


@dataclass(frozen=True, slots=True, eq=False)
class MolecularFrame:
    """Immutable atom snapshot with original simulation cell, PBC and frame time."""

    crystal: Crystal
    index: int
    time_ps: float | None
    simulation_cell_A: np.ndarray | None
    pbc: tuple[bool, bool, bool]
    unwrapped: bool
    source_name: str


def _ase_frames(path, format_name):
    try:
        from ase.io import iread, read
    except ImportError as exc:
        raise ImportError("molecular structures require NRSS-XRD[md] or NRSS-XRD[chemistry]") from exc
    if format_name in ("mol", "sdf"):
        with path.open() as handle:
            lines = []
            for line in handle:
                if line.rstrip() == "$$$$":
                    if lines:
                        yield _mol_record(lines, read)
                    lines.clear()
                else:
                    lines.append(line)
            if any(line.strip() for line in lines):
                yield _mol_record(lines, read)
    else:
        yield from iread(path, format=format_name, index=":")


def _mol_record(lines, reader):
    if len(lines) < 4 or re.search(r"\b2D\b", lines[1], re.IGNORECASE):
        raise ValueError("MOL/SDF records require explicit three-dimensional coordinates")
    if "V3000" in lines[3]:
        raise ValueError("MOL/SDF currently supports V2000 coordinate records")
    atoms = reader(StringIO("".join(lines)), format="mol")
    if not re.search(r"\b3D\b", lines[1], re.IGNORECASE) and not np.any(atoms.positions[:, 2]):
        raise ValueError("planar MOL/SDF records require a 3D coordinate flag")
    return atoms


def _snapshot(positions, labels, elements, box, pbc, *, index, time, unwrapped, path):
    vectors = None if box is None or not np.any(box) else np.asarray(box, dtype=float).T
    usable = vectors is not None and np.linalg.matrix_rank(vectors) == 3
    crystal = Crystal(positions, site_ids=labels, elements=elements, cell=vectors if usable else None)
    return MolecularFrame(
        crystal, index, time, None if vectors is None else frozen(vectors), tuple(bool(x) for x in pbc),
        unwrapped, path.name,
    )


def _trajectory(path, topology, *, unwrapped, site_ids, elements, frames):
    try:
        import MDAnalysis as mda
        from MDAnalysis.exceptions import NoDataError
    except ImportError as exc:
        raise ImportError("topology-backed trajectories require NRSS-XRD[md]") from exc
    universe = mda.Universe(str(topology), str(path))
    try:
        atoms = universe.atoms
        if elements is None:
            try:
                elements = tuple(str(value) for value in atoms.elements)
            except NoDataError as exc:
                raise ValueError("topology has no elemental identities; supply elements explicitly") from exc
            if any(not value for value in elements):
                raise ValueError("topology contains unidentified elements; supply elements explicitly")
        if site_ids is None:
            try:
                site_ids = tuple(f"{segid}/{resid}/{name}/{index}" for index, (segid, resid, name) in enumerate(
                    zip(atoms.segids, atoms.resids, atoms.names, strict=True),
                ))
            except NoDataError:
                site_ids = tuple(f"site_{index}" for index in range(len(atoms)))
        for timestep in universe.trajectory[frames]:
            box = timestep.triclinic_dimensions
            try:
                positions = atoms.unwrap(compound="fragments", reference=None, inplace=False) if unwrapped else atoms.positions
            except NoDataError as exc:
                raise ValueError("trajectory unwrapping requires bonded topology fragments") from exc
            yield _snapshot(
                positions, site_ids, elements, box, (box is not None,) * 3, index=timestep.frame,
                time=float(timestep.time), unwrapped=unwrapped, path=path,
            )
    finally:
        universe.trajectory.close()


def read_molecular_frames(path, *, topology=None, site_ids=None, elements=None, frame_slice=slice(None), unwrap=False):
    """Yield stable site snapshots from GRO, XYZ, extXYZ, MOL/SDF, PDB or a trajectory.

    With ``topology`` use MDAnalysis and require declared elemental types or
    an explicit override. ASE handles standalone structures. Reader positions
    are in Å, cells use columns, and raw trajectory time is in ps. A bonded
    topology is required for fragment unwrapping.
    """
    path = Path(path)
    if not isinstance(frame_slice, slice) or (frame_slice.step is not None and frame_slice.step < 1) or any(
        value is not None and value < 0 for value in (frame_slice.start, frame_slice.stop)
    ):
        raise ValueError("frame_slice must select nonnegative frames in increasing order")
    labels = None if site_ids is None else tuple(site_ids)
    species = None if elements is None else tuple(elements)
    if topology is not None:
        yield from _trajectory(path, topology, unwrapped=unwrap, site_ids=labels, elements=species, frames=frame_slice)
        return
    if unwrap:
        raise ValueError("unwrap requires a topology-backed trajectory")
    formats = {"gro": "gromacs", "xyz": "extxyz", "extxyz": "extxyz", "mol": "mol", "sdf": "sdf", "pdb": "proteindatabank"}
    suffix = path.suffix.lower().lstrip(".")
    if suffix not in formats:
        raise ValueError("unsupported molecular format; supply a topology for trajectory data")
    original_ids = original_species = None
    lo = 0 if frame_slice.start is None else frame_slice.start
    step = 1 if frame_slice.step is None else frame_slice.step
    for index, atoms in islice(enumerate(_ase_frames(path, formats[suffix])), lo, frame_slice.stop, step):
        identity = atoms.arrays.get("site_id", atoms.arrays.get("id"))
        current_ids = labels
        if current_ids is None and identity is not None:
            current_ids = tuple(str(value) for value in identity)
        current_species = species if species is not None else tuple(atoms.get_chemical_symbols())
        if original_species is not None and (current_species != original_species or current_ids != original_ids):
            raise ValueError(f"frame {index} changes the selected atom identities")
        original_ids, original_species = current_ids, current_species
        time = float(atoms.info["time_ps"]) if "time_ps" in atoms.info else None
        yield _snapshot(
            atoms.positions, current_ids, current_species, atoms.cell.array, atoms.pbc, index=index,
            time=time, unwrapped=False, path=path,
        )
