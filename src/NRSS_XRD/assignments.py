"""Explicit optical assignments from safe YAML and in-memory site maps."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .conventions import rotation


def read_yaml(path):
    """Load a safe YAML or JSON mapping and reject duplicate keys."""
    import yaml

    class UniqueKeys(yaml.SafeLoader):
        pass

    def construct_mapping(loader, node):
        loader.flatten_mapping(node)
        mapping = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node)
            if key in mapping:
                raise ValueError(f"duplicate assignment key {key!r}")
            mapping[key] = loader.construct_object(value_node)
        return mapping

    UniqueKeys.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, construct_mapping)
    document = yaml.load(Path(path).read_text(), Loader=UniqueKeys)
    if not isinstance(document, Mapping):
        raise ValueError("assignment file must contain a mapping")
    return document


def build_from_sidecar(path):
    """Resolve the supported v0.1 sidecar to a crystal, material registry and site map."""
    from .crystal import Crystal
    from .diffraction import Material, SiteMap
    from .optics import OpticalConstants

    path = Path(path)
    document = read_yaml(path)
    if document.get("schema") != "nrss_xrd_assignments" or document.get("version") not in ("0.1", "0.1-draft"):
        raise ValueError("unsupported assignments schema or version")
    unknown = document.keys() - {"schema", "version", "crystal", "optics", "scalar_by_element", "sites"}
    if unknown:
        raise ValueError(f"unknown assignment fields {sorted(unknown)}")
    crystal_info = dict(document["crystal"])
    crystal = Crystal.from_file(path.parent / crystal_info.pop("file"), **crystal_info)
    optics_info = document["optics"]
    optical_path = path.parent / optics_info["file"]
    variant = optics_info.get("variant")
    cif = crystal._cif_provenance
    if cif is None:
        raise ValueError("assignment sidecars require CIF parent labels")
    parent_records = {record.site_id: record for record in cif.expansion}
    known_parents = {record.parent_id for record in parent_records.values()}
    sites = document.get("sites", {})
    scalar = document.get("scalar_by_element", {})
    extra_sites = sites.keys() - known_parents
    if extra_sites:
        raise ValueError(f"unknown parent sites {sorted(extra_sites)}")
    explicit = {}
    for label, binding in sites.items():
        key = binding["materialID"]
        name = binding["response"]
        if key in explicit and explicit[key] != name:
            raise ValueError(f"assignments[{label!r}] reuses material {key} for different responses")
        explicit[key] = name
    by_response = {}
    registry = {}
    for key, name in explicit.items():
        if name in by_response:
            raise ValueError(f"response {name!r} has conflicting material IDs")
        by_response[name] = key
    frames, by_site = {}, {}
    for site, element in zip(crystal.site_ids, crystal.elements, strict=True):
        parent = parent_records[site].parent_id
        if parent in sites:
            binding = sites[parent]
            unknown = binding.keys() - {"materialID", "response", "frame", "active_axis_xyz", "angle_deg", "apply_symmetry_once"}
            if unknown:
                raise ValueError(f"assignments[{parent!r}] has unknown fields {sorted(unknown)}")
            name, key = binding["response"], binding["materialID"]
            if binding.get("frame") != "local_to_crystal" or binding.get("apply_symmetry_once") is not True:
                raise ValueError(f"assignments[{parent!r}] requires local_to_crystal and apply_symmetry_once")
            frames[site] = rotation(binding["active_axis_xyz"], binding["angle_deg"])
        else:
            name = scalar.get(element)
            if name is None:
                raise ValueError(f"assignments missing site {site!r} (element {element})")
            if name not in by_response:
                key = max(by_response.values(), default=0) + 1
                by_response[name] = key
            else:
                key = by_response[name]
        if key not in registry:
            registry[key] = Material(key, name, OpticalConstants.from_hdf5(optical_path, variant=variant, response=name))
        optics = registry[key].optical_constants
        expected = optics.metadata.get("element")
        if expected is not None and expected != element:
            raise ValueError(f"assignments[{site!r}] has element {element}, response {name!r} has {expected}")
        if optics.scope != "site":
            raise ValueError(f"assignments[{site!r}] needs a site response; {name!r} is {optics.scope}")
        if parent not in sites and optics.factors.ndim != 1:
            raise ValueError(f"assignments[{site!r}] needs an explicit tensor binding")
        by_site[site] = key
    return crystal, registry, SiteMap(by_site, frames=frames)


def orient_site_factors(crystal, site_map, values):
    """Apply supplied local frames and one CIF operation to each tensor response."""
    if not any(value.ndim == 3 for value in values.values()):
        return np.stack([values[site_map.by_site[site]] for site in crystal.site_ids], axis=1), {}
    mates = {}
    basis_inverse = None
    cif = crystal._cif_provenance
    if cif is not None:
        import gemmi

        mates = {item.site_id: item for item in cif.expansion}
        basis_inverse = np.linalg.inv(crystal.cell_A)

    answer = []
    fixed_sites = {site: name for site, name in site_map.tensor_frames.items() if name in ("specimen", "lab")}
    fixed = {name: {} for name in sorted(set(fixed_sites.values()))}
    for site in crystal.site_ids:
        value = values[site_map.by_site[site]]
        if value.ndim == 1:
            answer.append(value[:, None, None] * np.eye(3))
            continue
        if site in fixed_sites:
            fixed[fixed_sites[site]][site] = value
            answer.append(np.zeros_like(value))
            continue
        frame = site_map.frames.get(site)
        if frame is not None:
            value = frame @ value @ frame.T
        if site in mates:
            record = mates[site]
            rotation_matrix = np.asarray(gemmi.Op(record.operation).float_seitz())[:3, :3]
            transform = crystal.cell_A @ rotation_matrix @ basis_inverse
            rotated = transform @ value @ transform.T
            for symmetry in record.equivalent_operations:
                alternative = np.asarray(gemmi.Op(symmetry).float_seitz())[:3, :3]
                mate_transform = crystal.cell_A @ alternative @ basis_inverse
                if not np.allclose(rotated, mate_transform @ value @ mate_transform.T, rtol=1e-10, atol=1e-10):
                    raise ValueError(f"tensor at special site {record.parent_id!r} violates stabilizer {symmetry}")
            value = rotated
        answer.append(value)
    zero = np.zeros_like(answer[0])
    frames = {
        name: np.stack([values.get(site, zero) for site in crystal.site_ids], axis=1)
        for name, values in fixed.items() if values
    }
    return np.stack(answer, axis=1), frames
