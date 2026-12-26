"""Aperture sums and a bin-integrated local Gaussian fit."""

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

from .conventions import real_array


def _window(value, name):
    edges = real_array(value, name)
    if edges.shape != (2,) or edges[0] >= edges[1]:
        raise ValueError(f"{name} must give a lower and upper bound in angular Å⁻¹")
    return edges


def _normal_mass(lower, upper, center, sigma):
    a, b = (lower-center)/sigma, (upper-center)/sigma
    return np.where(a > 0, ndtr(-a)-ndtr(-b), ndtr(b)-ndtr(a))


def reduce_peak_profile(q_edges_Ainv, integrated, *, variance=None, valid=None, fixed_window_Ainv=None,
                        predicted_center_Ainv=None, moving_half_width_Ainv=None, fit_window_Ainv=None,
                        unresolved_overlap=False):
    """Reduce one signed peak profile on increasing physical angular Å⁻¹ edges.

    Supply raw signal per bin, its independent measurement variance, and one
    validity flag per bin. Aperture boundaries split bins assuming constant
    density within a bin. Fit bins must be fully inside the fit window.
    A Gaussian and an affine background are integrated over their actual
    edges. With no variance, the fit assumes constant bin-integral variance
    estimated from residuals. Fit conditioning is independent of intensity
    units. Model area includes tails and fitted accepted area excludes masked
    bins. Width resolution depends on physical bin support across the FWHM.
    """
    import xarray as xr

    edges = real_array(q_edges_Ainv, "q_edges_Ainv")
    if edges.ndim != 1 or len(edges) < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError("q_edges_Ainv must be a strictly increasing edge vector")
    left, right = edges[:-1], edges[1:]
    widths = right-left
    y = np.asarray(integrated)
    use = np.ones(len(left), bool) if valid is None else np.asarray(valid)
    if use.shape != left.shape or use.dtype.kind != "b":
        raise ValueError("valid must give one boolean per bin")
    if y.shape != left.shape or y.dtype.kind not in "iuf" or not np.isfinite(y[use]).all():
        raise ValueError("integrated must give one finite real number per live bin")
    y = y.astype(float)
    measurement = None if variance is None else np.asarray(variance)
    if measurement is not None and (
        measurement.shape != y.shape or measurement.dtype.kind not in "iuf"
        or not np.isfinite(measurement[use]).all() or np.any(measurement[use] <= 0)
    ):
        raise ValueError("variance must give one positive finite value per live bin")
    if not isinstance(unresolved_overlap, (bool, np.bool_)):
        raise ValueError("unresolved_overlap must be boolean")
    limits = edges[[0, -1]]
    fixed = limits if fixed_window_Ainv is None else _window(fixed_window_Ainv, "fixed_window_Ainv")
    fit = fixed if fit_window_Ainv is None else _window(fit_window_Ainv, "fit_window_Ainv")
    windows = {"fixed": fixed}
    if predicted_center_Ainv is not None or moving_half_width_Ainv is not None:
        center = real_array(predicted_center_Ainv, "predicted_center_Ainv")
        half = real_array(moving_half_width_Ainv, "moving_half_width_Ainv")
        if center.ndim or half.ndim or half <= 0:
            raise ValueError("moving aperture requires a scalar predicted center and positive half width")
        windows["moving"] = _window([center-half, center+half], "moving aperture")
    windows["fit"] = fit
    bounds = np.stack(list(windows.values()))
    overlap = np.maximum(0., np.minimum(right, bounds[:, 1, None])-np.maximum(left, bounds[:, 0, None]))
    fraction = overlap/widths * use
    support = (overlap*use).sum(axis=1)
    area = np.where(support > 0, fraction @ np.where(use, y, 0), np.nan)
    area_se = np.full(len(windows), np.nan)
    if measurement is not None:
        area_se = np.where(support > 0, np.sqrt(fraction**2 @ np.where(use, measurement, 0.)), np.nan)
    selected = use & (left >= fit[0]) & (right <= fit[1])
    labels = ("area", "center_Ainv", "fwhm_Ainv", "height_per_Ainv", "background_at_q_origin", "background_slope")
    estimates = np.full(len(labels), np.nan)
    uncertainty = estimates.copy()
    prediction = np.full(len(y), np.nan)
    status = "insufficient_degrees_of_freedom"
    accepted = np.nan
    origin = fit[0]+.5*(fit[1]-fit[0])
    span = .5*(fit[1]-fit[0])
    if unresolved_overlap:
        status = "unresolved_overlap"
    elif selected.sum() > 5:
        lo, hi = (left[selected]-origin)/span, (right[selected]-origin)/span
        scale = max(np.max(abs(y[selected])), np.finfo(float).tiny)
        observed = y[selected]/scale
        std = np.ones(len(lo)) if measurement is None else np.sqrt(measurement[selected])
        reference_std = std.min()
        relative_weight = reference_std/std
        basis = np.stack((hi-lo, (hi-lo)*(hi+lo)/2), axis=-1)
        base, *_ = np.linalg.lstsq(basis*relative_weight[:, None], observed*relative_weight, rcond=None)
        excess = observed-basis @ base
        if np.max(abs(excess)) <= 256*np.finfo(float).eps*np.max(abs(observed)):
            status = "vanished_peak"
        else:
            anchor = int(np.argmax(excess/(hi-lo)))
            sigma_min = max(1e-9, .04*np.min(hi-lo))
            start = [max(1., np.sum(np.maximum(excess, 0))), (lo[anchor]+hi[anchor])/2, .2, *base]

            def model(p):
                return p[0]*_normal_mass(lo, hi, p[1], p[2]) + basis @ p[3:]

            def jacobian(p):
                area, center, width = p[:3]
                a, b = (lo-center)/width, (hi-center)/width
                fa, fb = np.exp(-.5*np.stack((a, b))**2)/np.sqrt(2*np.pi)
                return relative_weight[:, None]*np.column_stack((
                    _normal_mass(lo, hi, center, width), area*(fa-fb)/width,
                    area*(a*fa-b*fb)/width, basis,
                ))

            opt = least_squares(
                lambda p: (model(p)-observed)*relative_weight, start, jac=jacobian, x_scale="jac",
                bounds=([0., -1., sigma_min, -np.inf, -np.inf], [np.inf, 1., 3., np.inf, np.inf]),
                ftol=1e-12, gtol=1e-12, xtol=1e-12,
            )
            mass, mu, sigma, offset, slope = opt.x
            height = mass/(np.sqrt(2*np.pi)*sigma*span)
            factor = np.sqrt(8*np.log(2))
            estimates[:] = mass*scale, origin+mu*span, sigma*span*factor, height*scale, offset*scale/span, slope*scale/span**2
            accepted = mass*scale*_normal_mass(lo, hi, mu, sigma).sum()
            prediction[selected] = model(opt.x)*scale
            _, singular, vectors = np.linalg.svd(opt.jac, full_matrices=False)
            if not opt.success:
                status = "optimizer_failed"
            elif singular[-1] <= 1e-10*singular[0]:
                status = "singular"
            else:
                transform = np.zeros((6, 5))
                transform[[0, 1, 2, 4, 5], range(5)] = [1., span, span*factor, 1/span, 1/span**2]
                transform[3, [0, 2]] = [1/(np.sqrt(2*np.pi)*sigma*span), -height/sigma]
                residual_scale = (reference_std/scale if measurement is not None
                                  else np.linalg.norm(opt.fun)/np.sqrt(len(lo)-5))
                uncertainty[:] = residual_scale*np.linalg.norm(transform @ vectors.T / singular, axis=-1)
                uncertainty[[0, 3, 4, 5]] *= scale
                fwhm = sigma*factor
                core = np.maximum(0., np.minimum(hi, mu+fwhm/2)-np.maximum(lo, mu-fwhm/2))
                if estimates[0] <= 2*uncertainty[0]:
                    status = "vanished_peak"
                elif sigma <= 1.1*sigma_min or (core.max() > .5*fwhm and accepted >= .999*estimates[0]):
                    status = "unresolved_width"
                else:
                    status = "truncated" if accepted < .999*estimates[0] else "resolved"
    return xr.Dataset(
        {
            "integrated": ("q_bin", y), "valid": ("q_bin", use), "fit_support": ("q_bin", selected),
            "fitted_integrated": ("q_bin", prediction), "signed_residual": ("q_bin", y-prediction),
            "aperture_bounds_Ainv": (("aperture", "bound"), bounds), "bin_fraction": (("aperture", "q_bin"), fraction),
            "observed_area": ("aperture", area), "observed_area_se": ("aperture", area_se),
            "covered_width_Ainv": ("aperture", support),
            "missing_width_Ainv": ("aperture", np.maximum(0., np.diff(bounds, axis=1)[:, 0]-support)),
            "parameter_value": ("parameter", estimates), "parameter_se": ("parameter", uncertainty),
            "fitted_accepted_peak_area": ((), accepted), "fitted_unobserved_peak_area": ((), estimates[0]-accepted),
        },
        coords={"q_edges_Ainv": ("q_edge", edges, {"units": "A^-1"}), "aperture": list(windows),
                "bound": ["lower", "upper"], "parameter": list(labels)},
        attrs={"fit_status": status, "background_q_origin_Ainv": origin, "model": "Gaussian area plus affine density",
               "variance": "estimated equal bin variance" if measurement is None else "supplied independent bin variances",
               "aperture_fraction_rule": "piecewise constant bin density",
               "moving_center": "predicted geometry" if "moving" in windows else "absent",
               "fitted_center": "inferred from bin-integrated values"},
    )
