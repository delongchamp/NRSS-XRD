"""Explicit detector weighting, finite-film attenuation and ROI reduction."""

import json

import numpy as np

from .conventions import real_array


def straight_path_absorption(thickness_nm, mu_in_nm_inv, mu_out_nm_inv, alpha_in_deg, alpha_out_deg, *, transmission=False):
    """Depth-average attenuation for a uniform film, with angles above its surface.

    For reflection the two path lengths start at the top interface. With
    ``transmission=True`` the exit path ends at the bottom interface. The
    result is dimensionless and excludes illuminated area or volume factors.
    """
    thickness = real_array(thickness_nm, "thickness_nm")
    mu_in = real_array(mu_in_nm_inv, "mu_in_nm_inv")
    mu_out = real_array(mu_out_nm_inv, "mu_out_nm_inv")
    a_in = real_array(alpha_in_deg, "alpha_in_deg")
    a_out = real_array(alpha_out_deg, "alpha_out_deg")
    if np.any(thickness < 0) or np.any(mu_in < 0) or np.any(mu_out < 0):
        raise ValueError("thickness and attenuation coefficients must be nonnegative")
    if np.any((a_in <= 0) | (a_in > 90)) or np.any((a_out <= 0) | (a_out > 90)):
        raise ValueError("path elevations must be in (0, 90] degrees")
    incident = thickness * mu_in / np.sin(np.deg2rad(a_in))
    outgoing = thickness * mu_out / np.sin(np.deg2rad(a_out))
    exponent = abs(incident - outgoing) if transmission else incident + outgoing
    fraction = -np.expm1(-exponent) / np.where(exponent > 0, exponent, 1)
    result = np.where(exponent > 0, fraction, 1)
    return result * np.exp(-np.minimum(incident, outgoing)) if transmission else result


def _aligned_weight(value, reference, name, *, fraction=False):
    import xarray as xr

    item = value if isinstance(value, xr.DataArray) else xr.DataArray(value)
    if not set(item.dims).issubset(reference.dims):
        raise ValueError(f"{name} use a scalar or labelled dimensions from I_raw")
    if any(item.sizes[dim] != reference.sizes[dim] for dim in item.dims):
        raise ValueError(f"{name} dimensions differ from I_raw")
    _, item = xr.align(reference, item, join="exact", copy=False)
    numeric = real_array(item.values, name)
    if np.any(numeric < 0) or (fraction and np.any(numeric > 1)):
        raise ValueError(f"{name} must be nonnegative" + (" and at most one" if fraction else ""))
    return item


def reduce_panel(
    dataset, *, roi=None, exposure=1., efficiency=1., footprint_fraction=1., attenuation=1., background=0., psf=None,
):
    """Apply physical pixel weighting once and integrate a fixed detector ROI.

    Inputs are scalars or xarray arrays with aligned named dimensions.
    Exposure is relative to the chosen incident monitor. Efficiency,
    footprint and attenuation are probabilities. Background uses the same
    weighted units as the detector output. A nonnegative odd-sized PSF
    distributes signal before detector efficiency, with zero outside the panel.
    """
    from scipy.signal import convolve
    import xarray as xr

    if "panel_reduction" in dataset.attrs:
        raise ValueError("the panel correction sequence has already been applied")
    required = {"I_raw", "solid_angle_sr", "valid"}
    if not required.issubset(dataset.data_vars) or not {"v", "u"}.issubset(dataset.I_raw.dims):
        raise ValueError("reduce_panel requires a raw fixed-panel diffraction dataset")
    raw = dataset.I_raw
    live = dataset.valid
    geometry = dataset.solid_angle_sr
    chosen = np.ones(geometry.shape, bool) if roi is None else np.asarray(roi)
    if chosen.shape != geometry.shape or chosen.dtype.kind != "b":
        raise ValueError("roi must be a boolean array with the detector shape")
    selection = xr.DataArray(chosen, dims=geometry.dims, coords=geometry.coords)
    if not np.any(chosen):
        raise ValueError("roi must contain at least one pixel")
    effective = live & selection
    weights = {
        name: _aligned_weight(value, raw, name, fraction=limits)
        for name, value, limits in (
            ("exposure", exposure, False), ("efficiency", efficiency, True),
            ("footprint_fraction", footprint_fraction, True), ("attenuation", attenuation, True),
            ("background", background, False),
        )
    }
    if json.loads(dataset.attrs.get("provenance_json", "{}")).get("solver") == "dwba" and np.any(weights["attenuation"].values != 1):
        raise ValueError("DWBA already includes attenuation in the layer fields")
    signal = raw.where(live, 0) * geometry * weights["exposure"] * weights["footprint_fraction"] * weights["attenuation"]
    psf_shape = None
    if psf is not None:
        kernel = real_array(psf, "psf")
        if kernel.ndim != 2 or any(size % 2 == 0 for size in kernel.shape) or np.any(kernel < 0) or not np.isfinite(kernel.sum()) or kernel.sum() <= 0:
            raise ValueError("psf must be an odd-sized nonnegative 2D kernel of positive mass")
        shape = [1] * signal.ndim
        shape[signal.get_axis_num("v")], shape[signal.get_axis_num("u")] = kernel.shape
        if signal.get_axis_num("v") > signal.get_axis_num("u"):
            kernel = kernel.T
        signal = signal.copy(data=convolve(signal.values, (kernel / kernel.sum()).reshape(shape), mode="same", method="direct"))
        psf_shape = list(shape)
    signal = (signal * weights["efficiency"]).where(effective)
    measured = signal + weights["background"]
    coverage = geometry.where(effective).sum(("v", "u")) / geometry.where(selection).sum(("v", "u"))
    result = dataset.assign(
        I_detector=measured.assign_attrs(units="electron^2 sr", background_included="true"),
        I_roi=measured.sum(("v", "u"), skipna=True, min_count=1).assign_attrs(units="electron^2 sr"),
        I_roi_signal=signal.sum(("v", "u"), skipna=True, min_count=1).assign_attrs(units="electron^2 sr"),
        roi_solid_angle_coverage=coverage.assign_attrs(units="1"),
    )
    result.attrs["panel_reduction"] = json.dumps({
        "sequence": ["solid_angle", "exposure", "footprint", "attenuation", "psf", "efficiency", "background", "roi"],
        "psf_shape": psf_shape,
    })
    return result
