"""Analytic finite domain, finite powder and detector reduction controls."""

import numpy as np
import pytest
import xarray as xr

from NRSS_XRD import EnergySchedule, PeakProfile, Texture, powder_debye, reduce_panel, straight_path_absorption


def test_anisotropic_peak_profile_mass_under_refinement_and_width():
    for fraction in (0., 0.37, 1.):
        widths = np.array([1e-7, 0.2, 0.5])
        peak = PeakProfile(widths, lorentzian_fraction=fraction)
        for axis, width in enumerate(widths):
            assert peak.density(np.eye(3)[axis] * width / 2) == pytest.approx(0.5 * peak.density([0, 0, 0]))
        edges = [np.array([-np.inf, -2*w, 0, 2*w, np.inf]) for w in widths]
        masses = peak.bin_mass(*edges)
        assert masses.sum() == pytest.approx(1.)
        for index, grid in enumerate(edges):
            edges[index] = np.sort(np.append(grid, grid[1] / 2))
        refined = peak.bin_mass(*edges)
        combined = refined[np.ix_([1, 2, 3], [1, 2, 3], [1, 2, 3])].sum()
        assert combined == pytest.approx(masses[1:3, 1:3, 1:3].sum())
    normal = PeakProfile([1, 1, 1])
    assert normal.bin_mass([9., 10.], [-np.inf, np.inf], [-np.inf, np.inf]).item() > 0


def test_debye_dimer_equals_phase_sample_and_preserves_complex_factors():
    q = np.array([0., 0.18, 0.67, 1.5])
    distance = 2.4
    f = np.array([2+1j, 1-2j])
    occupancy = [0.4, 0.9]
    u_iso = [0.03, 0.06]
    factors = f * occupancy * np.exp(-0.5 * q[:, None]**2 * u_iso)
    expected = np.sum(abs(factors)**2, axis=-1) + 2 * (factors[:, 0] * factors[:, 1].conj()).real * np.sinc(q * distance / np.pi)
    answer = powder_debye(q, [[0, 0, 0], [0, 0, distance]], f, occupancy=occupancy, u_iso_A2=u_iso)
    nodes = Texture.powder_3d(16, 5, 5)
    projected = nodes.pole_vectors([0, 0, 1])[:, 0, 2] * distance
    explicit = abs(factors[:, :1] + factors[:, 1:] * np.exp(-1j * q[:, None] * projected))**2 @ nodes.weights
    np.testing.assert_allclose(answer, expected, atol=2e-15)
    np.testing.assert_allclose(answer, explicit, atol=5e-15)


def test_straight_path_reflection_transmission_and_small_mu():
    p = np.linspace(0., 1., 30001)
    thickness = 80.
    a_in, a_out = 0.8, 1.6
    mu_in, mu_out = [0., .0004, .002], [.0001, .0008, .001]
    incident = thickness * np.asarray(mu_in)[:, None] / np.sin(np.deg2rad(a_in))
    outgoing = thickness * np.asarray(mu_out)[:, None] / np.sin(np.deg2rad(a_out))
    for transmission in (False, True):
        exponent = -incident * p - outgoing * (1 - p if transmission else p)
        reference = np.trapezoid(np.exp(exponent), p, axis=-1)
        computed = straight_path_absorption(thickness, mu_in, mu_out, a_in, a_out, transmission=transmission)
        np.testing.assert_allclose(reference, computed, rtol=1e-7)
        assert straight_path_absorption(thickness, 0, 0, a_in, a_out, transmission=transmission) == 1.


def test_reduction_conserves_an_interior_psf_and_checks_alignment():
    intensity = np.zeros((2, 5, 7, 1))
    intensity[:, 2, 3, :] = 4.
    data = xr.Dataset(
        {"I_raw": (("scan", "v", "u", "incident"), intensity), "solid_angle_sr": (("v", "u"), np.full((5, 7), 0.1)),
         "valid": (("scan", "v", "u"), np.ones((2, 5, 7), bool))},
        coords={"scan": [0, 1], "v": np.arange(5), "u": np.arange(7)},
    )
    exposure = xr.DataArray([0.3, 0.6], dims="scan", coords={"scan": [0, 1]})
    corrected = reduce_panel(data, exposure=exposure, efficiency=0.75, attenuation=0.4, footprint_fraction=0.5,
                             psf=[[1, 2, 4]], background=0.01)
    np.testing.assert_allclose(corrected.I_roi_signal[:, 0], 4 * 0.1 * 0.75 * 0.4 * 0.5 * exposure)
    np.testing.assert_allclose(corrected.I_roi[:, 0] - corrected.I_roi_signal[:, 0], 0.35)
    np.testing.assert_allclose(corrected.I_detector[0, 2, 2:5, 0].values - 0.01, np.array([1, 2, 4]) / 7 * corrected.I_roi_signal[0, 0].item())
    np.testing.assert_allclose(corrected.roi_solid_angle_coverage, 1.)
    with pytest.raises(ValueError, match="already been applied"):
        reduce_panel(corrected)
    with pytest.raises(ValueError, match="scan"):
        reduce_panel(data, exposure=exposure.assign_coords(scan=[1, 0]))


def test_bandwidth_averages_node_intensities_without_filling_support():
    schedule = EnergySchedule([2477.5, 2477.5], offset_eV=0.3, bandwidth_sigma_eV=[0.02, 0.4], quadrature_order=5)
    values = (schedule.nodes_eV - schedule.calibrated_eV[:, None])**2 + 2
    full, mass = schedule.average_intensity(values)
    np.testing.assert_allclose(full, 2 + np.array([0.02, 0.4])**2, atol=1e-13)
    np.testing.assert_allclose(mass, 1)
    valid = np.ones_like(values, bool)
    valid[0, 0] = False
    valid[1] = False
    values[~valid] = np.nan
    partial, mass = schedule.average_intensity(values, valid=valid)
    assert partial[0] < full[0]
    assert mass[0] == pytest.approx(1 - schedule.weights[0])
    assert np.isnan(partial[1]) and mass[1] == 0
