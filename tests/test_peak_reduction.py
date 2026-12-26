"""Independent integrated-profile tests in signed reciprocal coordinates."""

from math import erf

import numpy as np
import pytest

from NRSS_XRD import reduce_peak_profile


def gaussian(edges, area, mu, sigma):
    values = np.array([erf((x-mu)/(sigma*np.sqrt(2))) for x in edges])
    return area*np.diff(values)/2


def test_peak_profile_recovery_and_aperture_motion():
    edges = np.linspace(-.9, .8, 351)
    edges[1:-1] += .0008*np.sin(np.arange(1, len(edges)-1))
    widths = np.diff(edges)
    area, sigma = 9.7, .036
    opts = dict(fixed_window_Ainv=[edges[142], edges[213]], fit_window_Ainv=[edges[0], edges[-1]],
                moving_half_width_Ainv=.13)
    fixed, moving = [], []
    for mu in (-.24, -.027, .24):
        background = widths*(.51+.3*((edges[1:]+edges[:-1])/2+.05))
        profile = gaussian(edges, area, mu, sigma) + background
        result = reduce_peak_profile(edges, profile, predicted_center_Ainv=mu, **opts)
        assert result.attrs["fit_status"] == "resolved"
        np.testing.assert_allclose(result.parameter_value.values[:4],
                                   [area, mu, 2*np.sqrt(2*np.log(2))*sigma, area/(sigma*np.sqrt(2*np.pi))],
                                   atol=2e-6, rtol=1e-6)
        exact = gaussian(np.array(opts["fixed_window_Ainv"]), area, mu, sigma)[0]
        aperture = result.bin_fraction.sel(aperture="fixed").values
        observed = result.observed_area.sel(aperture="fixed").item()-aperture @ background
        assert observed == pytest.approx(exact, abs=4e-15)
        fixed.append(observed)
        moving.append(result.observed_area.sel(aperture="moving").item()
                      - result.bin_fraction.sel(aperture="moving").values @ background)
    assert max(fixed)-min(fixed) > .95*area
    assert max(moving)-min(moving) < 5e-5*area


def test_peak_profile_masks_noise_overlap_and_flat():
    edges = np.linspace(-1, 1, 101)
    rng = np.random.default_rng(15320)
    area, center, sigma = 3.2, .143, .137
    y = gaussian(edges, area, center, sigma) + np.diff(edges)*.7
    valid = np.ones(len(y), bool)
    valid[58] = False
    var = np.full(len(y), .001**2)
    y = y + rng.normal(size=y.shape)*np.sqrt(var)
    y[~valid] = var[~valid] = np.nan
    fit = reduce_peak_profile(edges, y, valid=valid, variance=var, fixed_window_Ainv=[-1, 1])
    assert fit.attrs["fit_status"] == "truncated"
    assert fit.missing_width_Ainv.sel(aperture="fit").item() == pytest.approx(.02)
    assert fit.fitted_unobserved_peak_area.item() > 0
    assert fit.observed_area_se.sel(aperture="fixed").item() == pytest.approx(np.sqrt(np.nansum(var)))
    assert abs(fit.parameter_value.sel(parameter="area").item()-area) < 4*fit.parameter_se.sel(parameter="area").item()
    flat = reduce_peak_profile(edges, np.diff(edges))
    assert flat.attrs["fit_status"] == "vanished_peak"
    unresolved = reduce_peak_profile(edges, y, valid=valid, unresolved_overlap=True)
    assert unresolved.attrs["fit_status"] == "unresolved_overlap"
    assert np.isnan(unresolved.parameter_value).all()
    missing = reduce_peak_profile(edges, y, valid=valid, fixed_window_Ainv=[4, 5])
    assert missing.attrs["fit_status"] == "insufficient_degrees_of_freedom"
    assert np.isnan(missing.observed_area).all()


@pytest.mark.parametrize("supply_variance", [False, True])
def test_peak_fit_units_preserve_signal_estimates_and_uncertainties(supply_variance):
    edges = np.linspace(-.7, .8, 451)
    edges[1:-1] += .0004*np.sin(np.arange(1, 450))
    noise = np.random.default_rng(4510).normal(0, .0008, len(edges)-1)
    profile = gaussian(edges, 9.7, .24, .036) + .51*np.diff(edges) + noise
    baseline = reduce_peak_profile(edges, profile, variance=np.full_like(profile, .0008**2) if supply_variance else None)
    for scale in (1e-12, 1e12):
        variance = np.full_like(profile, (.0008*scale)**2) if supply_variance else None
        fit = reduce_peak_profile(edges, profile*scale, variance=variance)
        assert fit.attrs["fit_status"] == baseline.attrs["fit_status"] == "resolved"
        units = np.array([scale, 1., 1., scale, scale, scale])
        np.testing.assert_allclose(fit.parameter_value/units, baseline.parameter_value, rtol=2e-8, atol=2e-10)
        np.testing.assert_allclose(fit.parameter_se/units, baseline.parameter_se, rtol=2e-8, atol=2e-10)
        np.testing.assert_allclose(fit.fitted_integrated/scale, baseline.fitted_integrated, rtol=2e-8, atol=2e-10)
        np.testing.assert_allclose(fit.signed_residual/scale, baseline.signed_residual, rtol=2e-8, atol=2e-10)


def test_width_support_is_geometric_across_bin_refinement():
    for n in (200, 400, 801):
        edges = np.linspace(-1., 1., n+1)
        result = reduce_peak_profile(edges, gaussian(edges, 9.7, 0., .1)+.4*np.diff(edges))
        assert result.attrs["fit_status"] == "resolved"
    edges = np.linspace(-1., 1., 13)
    result = reduce_peak_profile(edges, gaussian(edges, 9.7, .021, .025)+.4*np.diff(edges))
    assert result.attrs["fit_status"] in ("unresolved_width", "singular")
