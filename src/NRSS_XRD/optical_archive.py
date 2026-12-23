"""Named v2 HDF5 responses and lossless legacy optical-view adapters."""

from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from .conventions import unit_vector
from .optics import OpticalConstants


_COMPONENTS = {"scalar": 1, "uniaxial": 2, "principal": 3, "symmetric": 6}
_LAYOUT = {"scalar": "scalar", "uniaxial": "parallel perpendicular", "principal": "x y z", "symmetric": "xx xy xz yy yz zz"}


def _plain(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray):
        return [_plain(item) for item in value.tolist()] if value.ndim else _plain(value.item())
    return value.item() if isinstance(value, np.generic) else value


def _attrs(node):
    return {key: _plain(value) for key, value in node.attrs.items()}


def _name(name):
    if not isinstance(name, str) or not name or name in (".", "..") or "/" in name:
        raise ValueError(f"invalid archive ID {name!r}")
    return name


def _required_choice(root, choice, description):
    keys = tuple(root)
    if choice is None and len(keys) == 1:
        return keys[0]
    if choice not in keys:
        raise ValueError(f"choose a valid {description} from {keys}, got {choice!r}")
    return choice


def _tensor(values, representation, orientation=None):
    if representation not in _COMPONENTS or values.ndim != 2 or values.shape[1] != _COMPONENTS[representation]:
        raise ValueError(f"values shape {values.shape} does not match representation {representation!r}")
    if representation == "scalar":
        return values[:, 0]
    if representation == "uniaxial":
        axis = unit_vector((0, 0, 1) if orientation is None else orientation, "uniaxial orientation")
        projector = np.outer(axis, axis)
        return values[:, 1, None, None] * np.eye(3) + (values[:, 0] - values[:, 1])[:, None, None] * projector
    tensor = np.zeros((len(values), 3, 3), dtype=values.dtype)
    if representation == "principal":
        tensor[:, np.arange(3), np.arange(3)] = values
    else:
        row, col = np.triu_indices(3)
        tensor[:, row, col] = tensor[:, col, row] = values
    return tensor


def _serialized_components(optics):
    values = optics.factors
    metadata = optics.metadata
    if values.ndim == 1:
        return "scalar", values[:, None], None
    representation = metadata.get("representation")
    if representation == "uniaxial":
        axis = unit_vector(metadata.get("orientation_vector", (0, 0, 1)), "orientation_vector")
        parallel = np.einsum("i,eij,j->e", axis, values, axis)
        perpendicular = (np.trace(values, axis1=1, axis2=2) - parallel) / 2
        components = np.stack([parallel, perpendicular], axis=1)
        if not np.allclose(_tensor(components, "uniaxial", axis), values, rtol=0, atol=5e-14):
            raise ValueError("declared uniaxial response has a different tensor symmetry")
        return representation, components, axis
    diagonal = np.diagonal(values, axis1=1, axis2=2)
    if representation == "principal":
        if not np.array_equal(_tensor(diagonal, "principal"), values):
            raise ValueError("declared principal response has off-diagonal tensor values")
        return representation, diagonal, None
    row, col = np.triu_indices(3)
    return "symmetric", values[:, row, col], None


def _legacy_group(archive, variant):
    variants = archive.get("variants")
    if variants is not None and (variant is not None or archive.attrs.get("default_variant") is not None):
        chosen = _required_choice(variants, variant or _plain(archive.attrs["default_variant"]), "variant")
        return variants[chosen]["dielectric_function"], variants[chosen], chosen
    if variant is not None:
        raise ValueError("legacy selected view has no named variant")
    if "entry/dielectric_function" not in archive:
        raise ValueError("legacy optical archive lacks /entry/dielectric_function")
    return archive["entry/dielectric_function"], archive["entry"], None


def _read_legacy(archive, variant, response):
    if response not in (None, "dielectric_function"):
        raise ValueError("legacy response must be dielectric_function")
    group, parent, selected = _legacy_group(archive, variant)
    energy = group["energy"][:]
    delta, beta = group["delta"][:], group["beta"][:]
    if delta.shape != (len(energy), 3) or beta.shape != delta.shape:
        raise ValueError("legacy delta and beta need isotropic, extraordinary, ordinary columns")
    orientation = group["orientation_vector"] if "orientation_vector" in group else None
    metadata = {
        "representation": "uniaxial",
        "variant": selected,
        "legacy_root": _attrs(archive),
        "legacy_dielectric_attrs": _attrs(group),
        "legacy_orientation_attrs": _attrs(orientation) if orientation is not None else {},
        "legacy_orientation_values": orientation[:].tolist() if orientation is not None else None,
        "legacy_isotropic_delta": delta[:, 0].tolist(),
        "legacy_isotropic_beta": beta[:, 0].tolist(),
    }
    axis = None
    if orientation is not None:
        values = np.asarray(orientation[:])
        if values.shape == (3,) and np.linalg.norm(values) > 0:
            axis = values
        elif values.shape == (3, 3) and np.linalg.norm(values[1]) > 0:
            axis = values[1]
    if axis is not None:
        metadata["orientation_vector"] = axis.tolist()
    intervals = parent["export_intervals_eV"][:] if "export_intervals_eV" in parent else None
    return OpticalConstants(
        energy, _tensor(delta[:, 1:] + 1j * beta[:, 1:], "uniaxial", axis), scope="bulk",
        quantity="index_decrement", intervals_eV=intervals, metadata=metadata,
    )


def _intersect_intervals(left, right):
    if right is None:
        return left
    if left is None:
        return right
    merged = [(max(lo, a), min(hi, b)) for lo, hi in left for a, b in right if max(lo, a) <= min(hi, b)]
    if not merged:
        raise ValueError("response and variant energy support do not intersect")
    return merged


def read_response(path, *, variant=None, response=None):
    """Read a named response, retaining its support, representation and provenance."""
    import h5py

    with h5py.File(path, "r") as archive:
        common = _attrs(archive)
        schema = common.get("schema")
        if schema != "nrss_optics":
            if schema in (None, "oc_from_gromacs") and "entry" in archive:
                return _read_legacy(archive, variant, response)
            raise ValueError(f"unsupported optical archive schema {schema!r}")
        version = str(common.get("version", ""))
        if version.split(".")[0] != "2":
            raise ValueError(f"unsupported nrss_optics version {version!r}")
        variant = _required_choice(archive["variants"], variant or common.get("default_variant"), "variant")
        selected = archive["variants"][variant]
        response = _required_choice(selected["responses"], response, "response")
        item = selected["responses"][response]
        metadata = _attrs(item)
        metadata.update(archive=common, variant=variant, response=response, variant_attributes=_attrs(selected))
        energy = item["energy_eV"][:]
        data = item["values"]
        quantity = metadata.get("quantity")
        kind = "custom"
        if quantity in ("total_forward", "forward_total"):
            kind, quantity = "forward_total", "electron_factors"
        elif quantity == "anomalous_correction":
            kind, quantity = "anomalous_correction", "electron_factors"
        elif quantity == "electron_factors":
            kind = metadata.get("kind", "custom")
        if quantity == "electron_factors":
            keys = ("fp", "fpp") if kind == "anomalous_correction" and "fp" in data else ("f1", "f2")
            components = data[keys[0]][:] - 1j * data[keys[1]][:]
        elif quantity == "index_decrement":
            components = data["delta"][:] + 1j * data["beta"][:]
        elif quantity == "susceptibility":
            components = data["chi_real"][:] + 1j * data["chi_imag"][:]
        else:
            raise ValueError(f"unsupported response quantity {quantity!r}")
        intervals = item["valid_intervals_eV"][:] if "valid_intervals_eV" in item else None
        variant_windows = selected["export_intervals_eV"][:] if "export_intervals_eV" in selected else None
        intervals = _intersect_intervals(intervals, variant_windows)
        # A variant can cover energies supplied by other responses.
        intervals = _intersect_intervals(intervals, [[energy[0], energy[-1]]])
        valid = item["valid_nodes"][:] if "valid_nodes" in item else None
        orientation = item["orientation_vector"][:].tolist() if "orientation_vector" in item else None
        if orientation is not None:
            metadata["orientation_vector"] = orientation
        if "provenance_json" in item:
            metadata["response_provenance"] = json.loads(item["provenance_json"].asstr()[()])
        offset = float(metadata.get("energy_offset_eV", selected.attrs.get("energy_offset_eV", 0)))
        return OpticalConstants(
            energy, _tensor(components, metadata["representation"], orientation), kind=kind,
            scope=metadata["scope"], quantity=quantity, intervals_eV=intervals,
            valid_nodes=valid, energy_offset_eV=offset, metadata=metadata,
        )


def write_archive(path, variants, *, material, default_variant=None, provenance=None):
    """Write nested variant and named OpticalConstants mappings to a new archive."""
    import h5py

    from . import __version__

    if not isinstance(variants, Mapping) or not variants:
        raise ValueError("variants must name at least one response mapping")
    if not isinstance(material, str) or not material:
        raise ValueError("material must be a nonempty name")
    selected = _required_choice(variants, default_variant, "default variant")
    entries = {}
    for variant, members in variants.items():
        if not isinstance(members, Mapping) or not members:
            raise ValueError(f"variant {variant!r} needs named responses")
        for response, optics in members.items():
            if not isinstance(optics, OpticalConstants) or optics.energy_eV is None:
                raise ValueError(f"response {response!r} needs OpticalConstants on an energy grid")
            entries[_name(variant), _name(response)] = (optics, _serialized_components(optics))
    common_metadata = json.dumps({} if provenance is None else provenance, allow_nan=False, sort_keys=True)
    with h5py.File(path, "x") as archive:
        archive.attrs.update(
            schema="nrss_optics", version="2.0.0", material_id=material, default_variant=selected,
            producer="NRSS-XRD", producer_version=__version__, created_utc=datetime.now(timezone.utc).isoformat(),
            convention="exp(-iwt), exp(-iq.r), stored f1 and f2, n = 1 - delta + i beta",
            provenance_json=common_metadata,
        )
        entry = archive.create_group("entry")
        entry.attrs.update(NX_class="NXentry", selected_variant=selected)
        entry.create_group("sample").attrs["name"] = material
        entry.create_group("optical_constants_origin")
        for variant, response in entries:
            optics, (representation, values, orientation) = entries[variant, response]
            group = archive.create_group(f"variants/{variant}/responses/{response}")
            metadata = optics.metadata
            group.attrs.update(
                scope=optics.scope, quantity=optics.quantity, kind=optics.kind,
                representation=representation, components=_LAYOUT[representation],
                energy_offset_eV=optics.energy_offset_eV,
                units="electrons" if optics.quantity == "electron_factors" else "dimensionless",
                frame=metadata.get("frame", "isotropic" if representation == "scalar" else "cartesian"),
                interpolation="linear_in_support",
            )
            for field in ("normalization", "reference_axes", "element", "averaging", "source"):
                if field in metadata:
                    group.attrs[field] = metadata[field]
            group["energy_eV"] = optics.energy_eV
            group["valid_intervals_eV"] = optics.intervals_eV
            group["valid_nodes"] = optics.valid_nodes
            group["provenance_json"] = json.dumps(metadata, allow_nan=False, sort_keys=True)
            if orientation is not None:
                group["orientation_vector"] = orientation
            pair = {
                "electron_factors": ("fp", "fpp", -1) if optics.kind == "anomalous_correction" else ("f1", "f2", -1),
                "index_decrement": ("delta", "beta", 1),
                "susceptibility": ("chi_real", "chi_imag", 1),
            }[optics.quantity]
            group["values/" + pair[0]] = values.real
            group["values/" + pair[1]] = pair[2] * values.imag
        candidates = [
            (key, optics) for (variant, key), (optics, _) in entries.items()
            if variant == selected and optics.quantity == "index_decrement"
        ]
        if len(candidates) == 1:
            try:
                legacy_values = _legacy_values(candidates[0][1])
            except ValueError:
                entry.attrs["projection_status"] = "no lossless uniaxial dielectric export"
            else:
                _write_legacy_view(entry, candidates[0][1], legacy_values)


def copy_archive(source, target):
    """Copy all HDF5 payloads and opaque metadata verbatim to a new destination."""
    original = Path(source)
    with original.open("rb") as src, Path(target).open("xb") as dst:
        shutil.copyfileobj(src, dst)


def read_henke(path, *, kind):
    """Read tabulated support from a Henke text file, excluding sentinel rows."""
    source = Path(path)
    payload = source.read_bytes()
    rows = []
    for line in payload.decode("utf-8-sig").splitlines():
        cols = line.split()
        if len(cols) < 3:
            continue
        try:
            row = tuple(float(term) for term in cols[:3])
        except ValueError:
            if rows:
                raise ValueError(f"bad Henke table row {line!r}") from None
            continue
        rows.append(row)
    array = np.asarray(rows)
    if array.ndim != 2:
        raise ValueError("Henke text must contain energies, f1 and f2")
    e, f1, f2 = array.T
    live = (f1 > -9990) & (f2 >= 0)
    return OpticalConstants.from_table(
        e, np.where(live, f1, 0), np.where(live, f2, 0), kind=kind, valid_nodes=live,
        metadata={"source": source.name, "source_sha256": hashlib.sha256(payload).hexdigest()},
    )


def read_nrss_dict(rows):
    """Convert a legacy NRSS optical dictionary to a bulk response."""
    if not isinstance(rows, Mapping) or not rows:
        raise ValueError("NRSS optical constants must be a nonempty energy dictionary")
    sorted_rows = sorted((float(energy), value) for energy, value in rows.items())
    energy, values = zip(*sorted_rows, strict=True)
    values = np.asarray(values)
    if values.shape != (len(energy), 4) or values.dtype.kind not in "fiu":
        raise ValueError("NRSS optical values must be [delta_para, beta_para, delta_perp, beta_perp]")
    parallel, perpendicular = values[:, 0] + 1j * values[:, 1], values[:, 2] + 1j * values[:, 3]
    axes = np.stack([parallel, perpendicular], axis=1)
    return OpticalConstants(
        energy, _tensor(axes, "uniaxial"), scope="bulk", quantity="index_decrement",
        metadata={"representation": "uniaxial", "orientation_vector": [0, 0, 1], "source": "NRSS dictionary"},
    )


def _uniaxial_components(optics, values):
    if optics.scope != "bulk" or optics.quantity != "index_decrement":
        raise ValueError("legacy export requires a bulk index decrement")
    if values.ndim == 1:
        return values, values
    axis = unit_vector(optics.metadata.get("orientation_vector", (0, 0, 1)), "orientation_vector")
    parallel = np.einsum("i,eij,j->e", axis, values, axis)
    perpendicular = (np.trace(values, axis1=1, axis2=2) - parallel) / 2
    if not np.allclose(
        _tensor(np.stack([parallel, perpendicular], axis=1), "uniaxial", axis),
        values, atol=5e-14, rtol=0,
    ):
        raise ValueError("legacy optical export would discard tensor information")
    return parallel, perpendicular


def _legacy_values(optics):
    # The legacy file has no portable way to encode gaps or a masked native donor.
    energy = optics.energy_eV
    if optics.intervals_eV.shape != (1, 2) or not np.all(optics.valid_nodes):
        raise ValueError("a legacy view cannot encode disjoint or masked support")
    live = (energy >= optics.intervals_eV[0, 0]) & (energy <= optics.intervals_eV[0, 1])
    parallel, perpendicular = _uniaxial_components(optics, optics.factors[live])
    metadata = optics.metadata
    if "legacy_isotropic_delta" in metadata and "legacy_isotropic_beta" in metadata:
        isotropic = (
            np.asarray(metadata["legacy_isotropic_delta"]) + 1j * np.asarray(metadata["legacy_isotropic_beta"])
        )[live]
    else:
        isotropic = (parallel + 2 * perpendicular) / 3
    return energy[live] + optics.energy_offset_eV, np.stack([isotropic, parallel, perpendicular], axis=1)


def _write_legacy_view(entry, optics, legacy_values):
    energy, values = legacy_values
    view = entry.create_group("dielectric_function")
    metadata = optics.metadata
    view.attrs.update(metadata.get("legacy_dielectric_attrs", {}))
    view["energy"] = energy
    view["delta"] = values.real
    view["beta"] = values.imag
    orientation = metadata.get("legacy_orientation_values")
    if orientation is None:
        orientation = [0, 0, 0] if optics.factors.ndim == 1 else metadata.get("orientation_vector", [0, 0, 1])
    view["orientation_vector"] = orientation
    view["orientation_vector"].attrs.update(metadata.get("legacy_orientation_attrs", {}))


def write_legacy_view(path, optics):
    """Write one compatible Gann-style view to a new HDF5 file."""
    import h5py

    legacy_values = _legacy_values(optics)
    with h5py.File(path, "x") as archive:
        archive.attrs["schema"] = "oc_from_gromacs"
        entry = archive.create_group("entry")
        entry.attrs["NX_class"] = "NXentry"
        entry.create_group("sample")
        entry.create_group("optical_constants_origin")
        _write_legacy_view(entry, optics, legacy_values)


def to_nrss_dict(optics, energies=None):
    """Export NRSS optical rows with explicit support for each output energy."""
    if optics.energy_eV is None and energies is None:
        raise ValueError("supply energies for a constant bulk optic")
    if energies is None:
        e = optics.energy_eV
        mask = np.any((e[:, None] >= optics.intervals_eV[:, 0]) & (e[:, None] <= optics.intervals_eV[:, 1]), axis=1)
        energies = e[mask & optics.valid_nodes] + optics.energy_offset_eV
    energies = np.atleast_1d(energies)
    parallel, perpendicular = _uniaxial_components(optics, optics.at(energies))
    return {
        float(energy): [para.real, para.imag, perp.real, perp.imag]
        for energy, para, perp in zip(energies, parallel, perpendicular, strict=True)
    }
