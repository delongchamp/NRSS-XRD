"""Labelled native results and portable real/imaginary NetCDF serialization."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import MappingProxyType

import numpy as np


@dataclass(frozen=True, slots=True)
class DiffractionResult:
    """A run result with native arrays and an on-demand host xarray copy."""

    _variables: dict
    _coordinates: dict
    _metadata_json: str
    _backend: object

    @property
    def native(self):
        """Map variable names to native arrays on the resolved backend."""
        return MappingProxyType({name: specification[1] for name, specification in self._variables.items()})

    @property
    def provenance(self):
        """Return a copy of the versioned run metadata."""
        return json.loads(self._metadata_json)

    def to_xarray(self):
        """Transfer native variables and produce an independent host Dataset."""
        import xarray as xr

        with self._backend.context():
            variables = {
                name: (dims, self._backend.to_host(array).copy(), dict(attrs))
                for name, (dims, array, attrs) in self._variables.items()
            }
        return xr.Dataset(variables, coords=self._coordinates, attrs={"provenance_json": self._metadata_json})


def select_energy(dataset, energy_eV):
    """Select an energy exactly when the Dataset has a unique energy grid."""
    index = dataset.coords["energy_eV"].to_index()
    if not index.is_unique:
        raise ValueError("energy_eV contains repeats; select through the scan coordinate")
    return dataset.isel(scan=index.get_loc(energy_eV))


def write_netcdf(dataset, path):
    """Write all complex variables and coordinates as explicitly paired real arrays."""
    portable = dataset.copy(deep=False)
    pairs = {}
    for name in tuple(dataset.variables):
        value = dataset[name]
        if value.dtype.kind != "c":
            continue
        real, imaginary = f"{name}__real", f"{name}__imag"
        if real in dataset.variables or imaginary in dataset.variables:
            raise ValueError(f"complex pairing for {name!r} conflicts with an existing variable")
        pairs[name] = [real, imaginary, name in dataset.coords]
        portable = portable.drop_vars(name)
        portable[real] = (value.dims, value.values.real, dict(value.attrs))
        portable[imaginary] = (value.dims, value.values.imag)
    portable.attrs["nrss_xrd_netcdf_schema"] = "1"
    portable.attrs["nrss_xrd_complex_pairs"] = json.dumps(pairs, sort_keys=True)
    portable.to_netcdf(path, engine="h5netcdf")


def read_netcdf(path):
    """Load a portable Dataset and reconstruct complex variables and coordinates."""
    import xarray as xr

    with xr.open_dataset(path, engine="h5netcdf") as opened:
        dataset = opened.load()
    if dataset.attrs.pop("nrss_xrd_netcdf_schema", None) != "1":
        raise ValueError("unsupported NRSS-XRD NetCDF schema")
    for name, (real, imaginary, coord) in json.loads(dataset.attrs.pop("nrss_xrd_complex_pairs")).items():
        attrs = dict(dataset[real].attrs)
        value = np.empty(dataset[real].shape, dtype=np.result_type(dataset[real].dtype, 1j))
        value.real = dataset[real].values
        value.imag = dataset[imaginary].values
        dataset[name] = (dataset[real].dims, value, attrs)
        dataset = dataset.drop_vars([real, imaginary])
        if coord:
            dataset = dataset.set_coords(name)
    return dataset


def write_run_config(provenance, path):
    """Write the versioned configuration and a checksum of its canonical payload."""
    payload = json.dumps(provenance, sort_keys=True, separators=(",", ":"), allow_nan=False)
    record = {"sha256": hashlib.sha256(payload.encode()).hexdigest(), "payload": provenance}
    Path(path).write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n")


def read_run_config(path):
    """Validate the version and payload checksum of a run configuration."""
    record = json.loads(Path(path).read_text())
    provenance = record["payload"]
    if provenance.get("schema_version") != 1:
        raise ValueError("unsupported NRSS-XRD run configuration schema")
    payload = json.dumps(provenance, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if hashlib.sha256(payload.encode()).hexdigest() != record["sha256"]:
        raise ValueError("run configuration checksum mismatch")
    return provenance
