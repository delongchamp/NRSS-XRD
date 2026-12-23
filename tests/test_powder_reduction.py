"""Analytic finite domain, finite powder and detector reduction controls."""

import numpy as np
import pytest
import xarray as xr

from NRSS_XRD import (EnergySchedule, FiniteDomain, PeakProfile, Texture, powder_debye, reduce_panel,
                      select_reflections, straight_path_absorption, Crystal)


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
    distance = 2.4
    q = np.array([0., 0.18, 0.67, 1.5, np.pi / distance])
    f = np.array([2+1j, 1-1j])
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
    diagonal = np.sum(abs(factors)**2, axis=-1)
    assert abs(answer[0] - diagonal[0]) > 0.7
    np.testing.assert_allclose(answer[-1], diagonal[-1], atol=2e-15)
    bare = powder_debye(q, [[0, 0, 0], [0, 0, distance]], f)
    np.testing.assert_allclose(bare, 7 + 2 * np.sinc(q * distance / np.pi), atol=2e-15)


def test_powder_finite_lattice_orientation_and_phase_refinement():
    from scipy.special import j0

    count, repeat = 24, 4.
    positions = np.arange(count) * repeat * np.array([[0.], [0.], [1.]])
    reciprocal = 2 * np.pi / repeat
    q = reciprocal * np.array([0., 0.93, 1., 1.07])
    domain = FiniteDomain((1, 1, count), np.diag([2., 2., repeat]))
    difference = np.arange(1, count)
    distance = difference * repeat
    phase = q[:, None] * distance
    substrate = count + 2 * (j0(phase) @ (count - difference))
    isotropic = count + 2 * (np.sinc(phase / np.pi) @ (count - difference))
    np.testing.assert_allclose(powder_debye(q, positions.T, np.ones(count)), isotropic, atol=2e-12)
    axis_to_x = [[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]

    for kind, expected in (("substrate", substrate), ("3d", isotropic)):
        errors = []
        for nodes in (8, 56, 192):
            if kind == "substrate":
                texture = Texture.powder_2d(nodes, base_rotation=axis_to_x)
                ray = np.array([1., 0., 0.])
            else:
                texture = Texture.powder_3d(nodes, 1, 1)
                ray = np.array([0., 0., 1.])
            vectors = q[:, None, None] * (ray @ texture.rotations)
            explicit = np.exp(-1j * (vectors @ positions)).sum(axis=-1)
            actual = domain.amplitude(vectors)
            np.testing.assert_allclose(actual, explicit, atol=5e-13)
            errors.append(max(abs(abs(actual)**2 @ texture.weights - expected)))
        assert errors[0] > .1
        assert errors[-1] / max(expected) < 1e-10
        assert errors[-1] < errors[1]


def test_powder_narrow_signed_lines_and_clipped_ring_area():
    from scipy.optimize import brentq
    from scipy.special import erf

    repeat, count = 4., 192
    cell = np.diag([2., 2., repeat])
    domain = FiniteDomain((1, 1, count), cell)
    crystal = Crystal([[0., 0., 0.]], cell=cell)
    orders = select_reflections(crystal, [2477.5])
    family = np.all(abs(orders.hkl) == [0, 0, 1], axis=-1)
    assert orders.multiplicity[family].sum() == 2
    center = 2 * np.pi / repeat
    np.testing.assert_allclose(2 * np.pi / orders.d_A[family], center)
    sites = np.arange(count) * repeat
    half_width = brentq(lambda q: abs(np.exp(-1j * q * sites).sum())**2 - count**2 / 2,
                        0, center / count, xtol=1e-15)
    assert 0.004 < 2 * half_width < .01
    np.testing.assert_allclose(abs(domain.amplitude([[0, 0, center + half_width]]))**2, count**2 / 2, rtol=1e-10)
    signed_area = []
    for samples in (64, 512, 2048):
        offset = (np.arange(samples) + .5) / samples - .5
        q = np.array([-center, center])[:, None] + center * offset
        signed_vectors = q[..., None] * [0., 0., 1.]
        actual = abs(domain.amplitude(signed_vectors))**2
        signed_area.append(actual.mean(axis=-1) * center)
    expected_area = count * center  # orthogonality of the signed phases over one period
    assert not np.allclose(signed_area[0], expected_area)
    np.testing.assert_allclose(signed_area[1:], expected_area, rtol=2e-13)

    # Isolated broadened lines use a Gaussian of the measured finite-line FWHM.
    # Capture a finite radial half-width and 3/8 of the azimuthal ring.
    profile = PeakProfile([2 * half_width, 0.03, 0.03])
    radial_fraction = erf(np.sqrt(np.log(2)))
    fractions = []
    for bins in (1, 8, 64):
        radial_edges = np.linspace(-half_width, half_width, bins + 1)
        fractions.append(profile.bin_mass(radial_edges, [-np.inf, np.inf], [-np.inf, np.inf]).sum())
    np.testing.assert_allclose(fractions, radial_fraction, atol=4e-15)
    ring_fraction = 3 / 8
    theta = np.arcsin(center * (12398.419843320026 / 2477.5) / (4 * np.pi))
    lp = (1 + np.cos(2 * theta)**2) / (2 * np.sin(theta)**2 * np.cos(theta))
    full_area = signed_area[-1].sum()
    captured = full_area * fractions[-1] * ring_fraction
    lost = full_area * (1 - radial_fraction * ring_fraction)
    np.testing.assert_allclose(captured + lost, 2 * expected_area, atol=2e-11)
    np.testing.assert_allclose(captured * lp, 2 * expected_area * radial_fraction * ring_fraction * lp, rtol=2e-13)
    assert not np.isclose(captured * lp, expected_area * radial_fraction * ring_fraction * lp)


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
