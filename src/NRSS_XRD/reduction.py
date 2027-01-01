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


def _blur(data, kernel):
    from scipy.signal import convolve

    v, u = data.get_axis_num("v"), data.get_axis_num("u")
    shape = [1] * data.ndim
    shape[v], shape[u] = kernel.shape
    ordered = kernel if v < u else kernel.T
    return data.copy(data=convolve(data.values, ordered.reshape(shape), mode="same", method="direct"))


def reduce_panel(
    dataset, *, roi=None, exposure=1., efficiency=1., footprint_fraction=1., attenuation=1., background=0., psf=None,
):
    """Apply physical pixel weighting once and integrate a fixed detector ROI.

    Inputs are scalars or xarray arrays with aligned named dimensions.
    Exposure is relative to the chosen incident monitor. Efficiency,
    footprint and attenuation are probabilities. Background uses the same
    weighted units as the detector output. A nonnegative odd-sized PSF
    distributes signal before detector efficiency and masking, with zero
    outside the panel and at rays blocked by the beamstop. Dead pixels can
    contribute to adjacent detector pixels. With a cropped solve, all
    illuminated PSF inputs of each selected pixel must have been computed.
    """
    import xarray as xr

    if "panel_reduction" in dataset.attrs:
        raise ValueError("the panel correction sequence has already been applied")
    required = {"I_raw", "solid_angle_sr", "valid"}
    if not required.issubset(dataset.data_vars) or not {"v", "u"}.issubset(dataset.I_raw.dims):
        raise ValueError("reduce_panel requires a raw fixed-panel diffraction dataset")
    raw = dataset.I_raw
    live = dataset.valid
    geometry = dataset.solid_angle_sr
    if roi is None:
        roi = dataset.get("roi", np.ones(geometry.shape, bool))
    if isinstance(roi, xr.DataArray):
        _, roi = xr.align(geometry, roi, join="exact", copy=False)
        if set(roi.dims) != set(geometry.dims):
            raise ValueError("roi dimensions must match the detector")
        roi = roi.transpose(*geometry.dims)
    chosen = np.asarray(roi)
    if chosen.shape != geometry.shape or chosen.dtype.kind != "b":
        raise ValueError("roi must be a boolean array with the detector shape")
    selection = xr.DataArray(chosen, dims=geometry.dims, coords=geometry.coords)
    if not np.any(chosen):
        raise ValueError("roi must contain at least one pixel")
    if "pixel_active" in dataset and bool((dataset.pixel_active & selection & ~live).any()):
        raise ValueError("ROI includes unresolved pixel integrals")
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
    support = dataset.get("support", live)
    illuminated = dataset.get("illuminated", xr.ones_like(live, dtype=bool))
    detector_active = dataset.get("detector_active", live)
    target = illuminated & detector_active & selection
    signal = dataset.get("I_psf_input", raw).where(support & illuminated, 0)
    signal = signal * geometry * weights["exposure"] * weights["footprint_fraction"] * weights["attenuation"]
    complete = support | ~illuminated
    psf_shape = None
    if psf is not None:
        kernel = real_array(psf, "psf")
        if kernel.ndim != 2 or any(size % 2 == 0 for size in kernel.shape) or np.any(kernel < 0) or not np.isfinite(kernel.sum()) or kernel.sum() <= 0:
            raise ValueError("psf must be an odd-sized nonnegative 2D kernel of positive mass")
        complete = _blur((illuminated & ~support).astype(np.int64), (kernel > 0).astype(np.int64)) == 0
        if bool((target & ~complete).any()):
            raise ValueError("PSF requires illuminated rays outside computed support; evaluate a larger panel ROI")
        signal = _blur(signal, kernel / kernel.sum())
        psf_shape = list(kernel.shape)
        effective = target
    signal = (signal * weights["efficiency"]).where(effective)
    measured = signal + weights["background"]
    target_area = geometry.where(target).sum(("v", "u"))
    full_area = dataset.get("pixel_full_solid_angle_sr", geometry)
    coverage = target_area / full_area.where(selection).sum(("v", "u"))
    support_coverage = geometry.where(target & complete).sum(("v", "u")) / target_area.where(target_area > 0)
    result = dataset.assign(
        I_detector=measured.assign_attrs(units="electron^2 sr", background_included="true"),
        I_roi=measured.sum(("v", "u"), skipna=True, min_count=1).assign_attrs(units="electron^2 sr"),
        I_roi_signal=signal.sum(("v", "u"), skipna=True, min_count=1).assign_attrs(units="electron^2 sr"),
        roi_solid_angle_coverage=coverage.assign_attrs(units="1"),
        roi_psf_support_coverage=support_coverage.assign_attrs(units="1"),
        psf_support_complete=complete,
    )
    result.attrs["panel_reduction"] = json.dumps({
        "sequence": ["solid_angle", "exposure", "footprint", "attenuation", "psf", "efficiency", "background", "roi"],
        "psf_shape": psf_shape,
    })
    return result
