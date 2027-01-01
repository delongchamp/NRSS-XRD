"""Energy-resolved detector response and measured linecut reduction."""

from dataclasses import dataclass
import json

import numpy as np

from .conventions import frozen, real_array
from .reduction import _aligned_weight, _blur


@dataclass(frozen=True, slots=True, eq=False)
class DetectorResponse:
    """Apply fluorescence, blur, efficiency, throughput and readout in order.

    Fluorescence is additive bin-integrated incident signal in electron² sr
    per intercepted illumination weight. It uses the same analyzer and
    incident axes as the modeled power. Efficiency and throughput are
    probabilities. Fields may be scalars or labeled xarray DataArrays.
    A PSF sums to at most one. Signal reaching beyond the sensor is lost.
    Readout background is added once per scan, in the reported output units.
    An absolute count conversion requires a photon-calibrated dose ledger
    and an explicit reduced-power calibration in counts per photon electron² sr.
    """

    fluorescence: object = 0.
    psf: np.ndarray | None = None
    efficiency: object = 1.
    throughput: object = 1.
    readout_background: object = 0.
    counts_per_photon_electron2_sr: float | None = None

    def __post_init__(self):
        import xarray as xr

        for name in ("fluorescence", "efficiency", "throughput", "readout_background"):
            value = getattr(self, name)
            if isinstance(value, xr.DataArray):
                object.__setattr__(self, name, value.copy(deep=True, data=frozen(value.values)))
            else:
                data = real_array(value, name)
                if data.ndim:
                    raise ValueError(f"{name} requires a scalar or named dimensions")
                object.__setattr__(self, name, float(data))
        if self.psf is not None:
            kernel = real_array(self.psf, "psf")
            if (kernel.ndim != 2 or not kernel.size or any(n % 2 == 0 for n in kernel.shape)
                    or np.any(kernel < 0) or not 0 < kernel.sum() <= 1 + 1e-14):
                raise ValueError("psf needs odd dimensions, nonnegative weights and total mass in (0, 1]")
            object.__setattr__(self, "psf", frozen(kernel))
        if self.counts_per_photon_electron2_sr is not None:
            scale = real_array(self.counts_per_photon_electron2_sr, "absolute detector calibration")
            if scale.ndim or scale <= 0:
                raise ValueError("absolute detector calibration must be a positive scalar")
            object.__setattr__(self, "counts_per_photon_electron2_sr", float(scale))

    def source_roi(self, target):
        """Return the source pixels that can contribute to selected readouts."""
        if self.psf is None:
            return target
        from scipy.signal import convolve

        return convolve(target.astype(np.int64), (self.psf[::-1, ::-1] > 0), mode="same", method="direct") > 0


def apply_scan_response(dataset, response, dose):
    """Apply the frozen instrument response before summing measured nodes."""
    if "detector_response" in dataset.attrs:
        raise ValueError("detector response was already applied")
    source = dataset.I_node_analyzed_integral_computed
    fluorescence = _aligned_weight(response.fluorescence, source, "fluorescence")
    efficiency = _aligned_weight(response.efficiency, source, "efficiency", fraction=True)
    throughput = _aligned_weight(response.throughput, source, "throughput", fraction=True)
    supported = dataset.node_computed
    target = dataset.detector_active & dataset.reporting_roi
    before = (source + fluorescence).where(supported, 0.)
    if response.psf is None:
        after = before
        readout = supported & target
    else:
        after = _blur(before, response.psf)
        readout = (_blur(supported.astype(np.int64), response.psf > 0) > 0) & target
    node_signal = (after * efficiency * throughput).where(readout)
    weight = dataset.node_weight if dose is None else dose.intercepted_weight
    signal = (node_signal * weight).sum("node", min_count=1, skipna=True)
    units = "electron^2 sr"
    if dose is not None:
        units = f"{units} {dose.intercepted_weight.attrs['units']}"
    if response.counts_per_photon_electron2_sr is not None:
        if dose is None or dose.intercepted_weight.attrs["units"] != "photons":
            raise ValueError("absolute counts need an incident photon calibration")
        units = "counts"
        signal = signal * response.counts_per_photon_electron2_sr
    background = _aligned_weight(response.readout_background, signal, "readout_background")
    dataset["node_readout_valid"] = readout
    if "node_planned_support" in dataset:
        planned = dataset.node_planned_support
        for name, contributors in (("planned", planned), ("accepted", planned & supported)):
            transfer = contributors.astype(float)
            if response.psf is not None:
                transfer = _blur(transfer, response.psf)
            dataset[f"node_readout_{name}_support"] = transfer.where(target, 0.).assign_attrs(
                units="1", measure="sum of PSF weights of geometrically eligible source pixels",
            )
    dataset["I_node_before_psf"] = before.assign_attrs(units="electron^2 sr")
    dataset["I_node_after_psf"] = after.assign_attrs(units="electron^2 sr")
    dataset["I_node_detector"] = node_signal.assign_attrs(units="electron^2 sr")
    dataset["I_detector_signal"] = signal.assign_attrs(units=units)
    dataset["I_detector"] = (signal + background).assign_attrs(units=units, background_included="true")
    dataset.attrs["detector_response"] = json.dumps({
        "order": ["footprint", "fluorescence", "psf", "efficiency", "throughput", "node_exposure", "readout_background"],
        "psf": None if response.psf is None else response.psf.tolist(), "psf_edge": "zero outside detector",
        "readout_calibration": response.counts_per_photon_electron2_sr,
    }, sort_keys=True)


def reduce_scan_peak(dataset, q_edges_Ainv, *, scan, analyzer, incident, v_slice=None,
                     variance=None, independent_bin_variance=False, complete_exposure_only=False,
                     pixel_fraction=None, assume_uniform_within_pixel=False, **windows):
    """Sum aligned detector columns and reduce one measured profile along u.

    The supplied physical edges must describe that linecut. Variance, when
    present, is already aggregated to those bins. With a PSF it may represent
    the diagonal of a correlated measurement covariance. The reducer uses
    independent-bin weights, so the caller must explicitly opt into that
    approximation when passing uncertainty.

    Spectral coverage is the accepted share of the planned node probability
    reaching the selected detector rows. Where a dose ledger is present,
    exposure coverage uses its intercepted weights. Fit quality and coverage
    are reported independently. Complete-exposure-only reduction excludes bins
    with missing exposure from aperture sums and fitting.

    A labeled pixel_fraction applies a post-readout weight to integrated
    detector samples, including readout background. It requires an explicit
    uniform-density assumption within each readout. For a physical window
    before blur, use RadialAperture when preparing the scan.
    """
    from .peak_reduction import reduce_peak_profile

    if "I_detector" not in dataset:
        raise ValueError("a measured detector response is required")
    if variance is not None and not independent_bin_variance:
        raise ValueError("declare the independent-bin variance approximation")
    if not isinstance(complete_exposure_only, (bool, np.bool_)):
        raise ValueError("complete_exposure_only must be boolean")
    if not isinstance(assume_uniform_within_pixel, (bool, np.bool_)):
        raise ValueError("assume_uniform_within_pixel must be boolean")
    if pixel_fraction is not None and not assume_uniform_within_pixel:
        raise ValueError("post-readout fractions require assume_uniform_within_pixel=True")
    select = dict(scan=scan, v=slice(None) if v_slice is None else v_slice)
    rows = dataset.I_detector.isel(scan=scan, analyzer=analyzer, incident=incident)
    fractions = None
    if pixel_fraction is not None:
        fractions = _aligned_weight(pixel_fraction, rows, "pixel_fraction", fraction=True)
        rows = (rows*fractions).where(fractions > 0.)
        if "v" in fractions.dims:
            fractions = fractions.isel(v=select["v"])
    rows = rows.isel(v=select["v"])
    profile = rows.sum("v", skipna=True, min_count=1) if "v" in rows.dims else rows
    valid = np.isfinite(profile.values)
    metrics = {}
    have_support = {"node_readout_planned_support", "node_readout_accepted_support"}.issubset(dataset)
    if have_support:
        planned = dataset.node_readout_planned_support.isel(**select)
        accepted = dataset.node_readout_accepted_support.isel(**select)
        if fractions is not None:
            planned, accepted = planned*fractions, accepted*fractions
        if "v" in planned.dims:
            planned = planned.sum("v")
            accepted = accepted.sum("v")
        for name, weight in (("spectral", "node_weight"), ("exposure", "intercepted_weight")):
            if weight not in dataset:
                continue
            node_weight = dataset[weight].isel(scan=scan)
            expected = (planned * node_weight).sum("node").values
            actual = (accepted * node_weight).sum("node").values
            metrics[name] = (expected, actual, node_weight.attrs.get("units", "1"))
            if complete_exposure_only:
                valid &= (expected > 0) & (actual >= expected * (1 - 64*np.finfo(float).eps))
    elif complete_exposure_only:
        raise ValueError("complete exposure requires planned and accepted detector support")
    result = reduce_peak_profile(q_edges_Ainv, profile.values, variance=variance, valid=valid, **windows)
    result.attrs.update(
        measured_units=dataset.I_detector.attrs["units"],
        covariance_treatment="independent bins; off-diagonal terms omitted",
        spectral_support_provenance="recorded" if have_support else "unavailable in input",
        exposure_selection="complete bins only" if complete_exposure_only else "available exposure",
        readout_weighting="fractional uniform-density approximation" if fractions is not None else "whole readouts",
    )
    if have_support:
        _report_coverage(result, metrics, planned, accepted, dataset.node_status.isel(scan=scan))
    return result


def _report_coverage(result, metrics, planned, accepted, node_status):
    """Attach coverage on the original physical support, including rejected bins."""
    bounds = result.aperture_bounds_Ainv.values
    left, right = np.lib.stride_tricks.sliding_window_view(result.q_edges_Ainv.values, 2).T
    overlap = np.maximum(0., np.minimum(right, bounds[:, 1, None]) - np.maximum(left, bounds[:, 0, None]))
    fraction = overlap / (right - left)
    fit = list(result.aperture.values).index("fit")
    fraction[fit] = (left >= bounds[fit, 0]) & (right <= bounds[fit, 1])
    missing = (planned - accepted).clip(min=0.)
    result.coords["node"] = planned.node
    result["node_status"] = node_status.drop_vars(
        [name for name in node_status.coords if name != "node"], errors="ignore",
    )
    result["node_missing_support"] = (("node", "q_bin"), missing.transpose("node", "u").values)
    result["node_incomplete_spectrum"] = ("node", (missing > 0).any("u").values)
    for name, (expected, actual, unit) in metrics.items():
        observed = np.minimum(expected, actual)
        coverage = np.divide(observed, expected, out=np.full_like(expected, np.nan), where=expected > 0)
        planned_window = fraction @ expected
        accepted_window = fraction @ observed
        windows = np.divide(accepted_window, planned_window, out=np.full_like(planned_window, np.nan),
                            where=planned_window > 0)
        result[f"{name}_coverage"] = ("q_bin", coverage, {"units": "1"})
        result[f"{name}_support_status"] = ("q_bin", np.where(
            expected == 0, "no planned support",
            np.where(coverage < 1 - 64*np.finfo(float).eps, "incomplete", "complete"),
        ))
        result[f"{name}_planned_weight"] = ("q_bin", expected, {"units": unit})
        result[f"{name}_accepted_weight"] = ("q_bin", observed, {"units": unit})
        result[f"{name}_missing_weight"] = ("q_bin", expected - observed, {"units": unit})
        result[f"aperture_{name}_coverage"] = ("aperture", windows, {"units": "1"})
        status = "spectrum" if name == "spectral" else "exposure"
        result[f"scan_incomplete_{status}"] = ((), bool(np.any(coverage < 1 - 64*np.finfo(float).eps)))
