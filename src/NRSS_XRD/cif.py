"""Gemmi CIF adapter and explicit audit of symmetry expansion."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from .conventions import cartesian_A, reciprocal_vectors, unit_vector


@dataclass(frozen=True, slots=True)
class SiteExpansion:
    """An expanded site and the CIF operations that produce its position."""

    site_id: str
    parent_id: str
    operation: str
    parent_fractional: tuple[float, float, float]
    fractional: tuple[float, float, float]
    equivalent_operations: tuple[str, ...]
    disorder_group: str | None


@dataclass(frozen=True, slots=True)
class CIFProvenance:
    """Crystal-file identity, declared setting and applied space-group operations."""

    source_name: str
    source_sha256: str
    block: str
    space_group: str
    hall: str
    operations: tuple[str, ...]
    symmetry: str
    expansion: tuple[SiteExpansion, ...]


def _operations(block, symmetry, gemmi):
    names = (
        "_space_group_name_H-M_alt", "_symmetry_space_group_name_H-M",
        "_space_group_name_Hall", "_symmetry_space_group_name_Hall",
        "_space_group_IT_number", "_symmetry_Int_Tables_number",
    )
    named = []
    number = None
    for tag in names:
        value = block.find_value(tag)
        if value is None or value in ("?", "."):
            continue
        value = gemmi.cif.as_string(value)
        if tag.endswith("number"):
            if number is not None and number != int(value):
                raise ValueError("CIF has inconsistent space-group numbers")
            number = int(value)
            continue
        if tag.endswith("Hall"):
            group = next((candidate for candidate in gemmi.spacegroup_table() if candidate.hall == value), None)
        else:
            group = gemmi.find_spacegroup_by_name(value)
        if group is None:
            raise ValueError(f"CIF {tag} has unsupported space group {value!r}")
        named.append(group)
    column = block.find_values("_space_group_symop_operation_xyz")
    if not len(column):
        column = block.find_values("_symmetry_equiv_pos_as_xyz")
    explicit = [gemmi.Op(gemmi.cif.as_string(value)).wrap() for value in column]
    if len({op.triplet() for op in explicit}) != len(explicit):
        raise ValueError("CIF contains duplicate symmetry operations")
    if len({group.hall for group in named}) > 1:
        raise ValueError("CIF space-group names disagree on setting")
    if explicit:
        ops = gemmi.GroupOps(explicit)
        ops.add_missing_elements()
        if len(ops) != len(explicit):
            raise ValueError("CIF explicit symmetry operations do not form a complete group")
        group = named[0] if named else gemmi.find_spacegroup_by_ops(ops)
        if named and ops != group.operations():
            raise ValueError("CIF explicit operations disagree with the declared space-group setting")
    else:
        group = named[0] if named else None
        if group is None and number not in (None, 1):
            raise ValueError("CIF needs a space-group setting or explicit operations")
        if group is None:
            group = gemmi.find_spacegroup_by_number(1)
        ops = group.operations()
    if number is not None and (group is None or number != group.number):
        raise ValueError("CIF space-group number disagrees with its setting or operations")
    if symmetry == "p1" and len(ops) != 1:
        raise ValueError("CIF symmetry='p1' requires a P1 declaration to avoid double expansion")
    by_name = {op.triplet(): op for op in ops}
    identity = by_name.pop("x,y,z")
    return group, (identity, *by_name.values())


def _cell_frame(matrix, x_hkl, z_uvw):
    if x_hkl is None and z_uvw is None:
        return matrix
    if x_hkl is None or z_uvw is None:
        raise ValueError("supply both x_hkl and z_uvw for a CIF frame")
    x = unit_vector(reciprocal_vectors(matrix, x_hkl), "x_hkl")
    z = unit_vector(cartesian_A(matrix, z_uvw), "z_uvw")
    if abs(x @ z) > 1e-12:
        raise ValueError("x_hkl and z_uvw must define orthogonal Cartesian axes")
    return np.stack([x, np.cross(z, x), z]) @ matrix


def _equivalent(a, b):
    difference = np.asarray(a) - b
    return np.all(np.abs(difference - np.rint(difference)) < 1e-7)


def read_cif(path, *, symmetry="expand", x_hkl=None, z_uvw=None, block_name=None):
    """Read small-molecule CIF, retaining unwrapped positions and expansion audit."""
    import gemmi

    from .crystal import Crystal

    if symmetry not in ("expand", "p1"):
        raise ValueError("symmetry must be 'expand' or 'p1'")
    source = Path(path)
    payload = source.read_bytes()
    document = gemmi.cif.read_string(payload.decode("utf-8"))
    block = document.sole_block() if block_name is None else document.find_block(block_name)
    if block is None:
        raise ValueError(f"CIF does not contain block {block_name!r}")
    small = gemmi.make_small_structure_from_block(block)
    matrix = _cell_frame(np.array(small.cell.orth.mat), x_hkl, z_uvw)
    group, operations = _operations(block, symmetry, gemmi)
    parent_labels = [site.label for site in small.sites]
    if not parent_labels or len(parent_labels) != len(set(parent_labels)):
        raise ValueError("CIF must contain nonempty, unique parent site labels")
    reciprocal_norms = np.linalg.norm(np.linalg.inv(matrix), axis=1)
    u_basis = matrix * reciprocal_norms
    audit, labels, positions, elements, occupancy, covariances = [], [], [], [], [], []
    multiplicity_by_site = {}
    multiplicity = block.find(["_atom_site_label", "_atom_site_symmetry_multiplicity"])
    for row in multiplicity:
        if row[1] not in ("?", "."):
            multiplicity_by_site[gemmi.cif.as_string(row[0])] = int(gemmi.cif.as_number(row[1]))
    prior_centres = {}
    for site in small.sites:
        parent = tuple(site.fract)
        element = site.element.name
        if element == "X":
            raise ValueError(f"CIF site {site.label!r} has unresolved element {site.type_symbol!r}")
        disorder = str(site.disorder_group) if site.disorder_group else None
        symmetry_class = (element, disorder)
        mates = []
        for operation in operations:
            fractional = tuple(operation.apply_to_xyz(parent))
            for mate in mates:
                if _equivalent(fractional, mate[0]):
                    mate[2].append(operation.triplet())
                    break
            else:
                mates.append((fractional, operation, []))
        declared = multiplicity_by_site.get(site.label)
        if declared is not None and declared != len(mates):
            raise ValueError(f"CIF site {site.label!r} has inconsistent symmetry multiplicity")
        if len(operations) > 1:
            centres = prior_centres.setdefault(symmetry_class, [])
            for previous_label, centre in centres:
                if any(_equivalent(centre, candidate[0]) for candidate in mates):
                    raise ValueError(
                        f"CIF sites {previous_label!r} and {site.label!r} overlap by symmetry; "
                        "check for a pre-expanded list or supply explicit disorder groups"
                    )
            centres.append((site.label, parent))
        if site.aniso.nonzero():
            covariance = u_basis @ np.asarray(site.aniso.as_mat33()) @ u_basis.T
        else:
            covariance = np.eye(3) * site.u_iso
        for index, (fractional, operation, aliases) in enumerate(mates):
            label = site.label if index == 0 else f"{site.label}@{index + 1}"
            transform = matrix @ np.asarray(operation.float_seitz())[:3, :3] @ np.linalg.inv(matrix)
            if not np.allclose(transform.T @ transform, np.eye(3), atol=1e-6, rtol=0):
                raise ValueError(f"CIF cell is inconsistent with operation {operation.triplet()!r}")
            labels.append(label)
            positions.append(fractional)
            elements.append(element)
            occupancy.append(site.occ)
            covariances.append(transform @ covariance @ transform.T)
            audit.append(SiteExpansion(label, site.label, operation.triplet(), parent, fractional, tuple(aliases), disorder))
    provenance = CIFProvenance(
        source.name, sha256(payload).hexdigest(), block.name,
        group.xhm() if group is not None else "explicit operations",
        group.hall if group is not None else "",
        tuple(op.triplet() for op in operations), symmetry, tuple(audit),
    )
    return Crystal(
        positions, cell=matrix, fractional=True, site_ids=labels, elements=elements,
        occupancy=occupancy, displacement_A2=covariances, provenance=provenance,
    )
