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
                     variance=None, independent_bin_variance=False, **windows):
    """Sum aligned detector columns and reduce one measured profile along u.

    The supplied physical edges must describe that linecut. Variance, when
    present, is already aggregated to those bins. With a PSF it may represent
    the diagonal of a correlated measurement covariance. The reducer uses
    independent-bin weights, so the caller must explicitly opt into that
    approximation when passing uncertainty.
    """
    from .peak_reduction import reduce_peak_profile

    if "I_detector" not in dataset:
        raise ValueError("a measured detector response is required")
    if variance is not None and not independent_bin_variance:
        raise ValueError("declare the independent-bin variance approximation")
    rows = dataset.I_detector.isel(
        scan=scan, analyzer=analyzer, incident=incident, v=slice(None) if v_slice is None else v_slice,
    )
    profile = rows.sum("v", skipna=True, min_count=1)
    result = reduce_peak_profile(q_edges_Ainv, profile.values, variance=variance, valid=np.isfinite(profile), **windows)
    result.attrs.update(
        measured_units=dataset.I_detector.attrs["units"],
        covariance_treatment="independent bins; off-diagonal terms omitted",
    )
    return result
