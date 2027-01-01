"""Independent angular moments, polarization transport and dose accounting."""

import numpy as np
import pytest

from NRSS_XRD import Beam, EnergySchedule, IlluminationSchedule


def test_tensor_product_bandwidth_divergence_quadratic():
    eps = .04
    beam = Beam.grazing(1.6, "p")
    spectrum = EnergySchedule([2400., 2410., 2400.], offset_eV=.1, bandwidth_sigma_eV=eps)
    illumination = IlluminationSchedule.gaussian(beam, spectrum, sigma_rad=[.004, .006], order=5)
    rng = illumination.angular_offsets_rad
    x = illumination.nodes_eV - spectrum.calibrated_eV[:, None]
    response = 2. + x*x/.01 + 4*rng[..., 0]**2 + 9*rng[..., 1]**2
    reduced, coverage = illumination.average_intensity(response)
    np.testing.assert_allclose(reduced, 2. + eps**2/.01 + 4*.004**2 + 9*.006**2, rtol=1e-10)
    np.testing.assert_allclose(coverage, 1., rtol=0, atol=1e-15)
    broadcast = IlluminationSchedule.gaussian(beam, EnergySchedule([2400., 2400.]), sigma_rad=[0., 0.])
    assert broadcast.weights.shape == (2, 1)
    np.testing.assert_array_equal(broadcast.beam_at(0, 0).fields([0.]), beam.fields([0.]))


def test_correlated_nodes_and_elliptical_transport():
    k = np.array([1., 0., 0.])
    field = np.array([0., .6, .8j])
    diffuse = np.outer(field, field.conj())
    beam = Beam(k, coherency=diffuse)
    schedule = IlluminationSchedule(beam, EnergySchedule([2400., 2400.]), angular_zero=[0, 1, 0],
                                    angular_offsets_rad=[[-.004, .007], [.01, .03]],
                                    joint_energy_offsets_eV=[-3., 2.], weights=[2., 3.])
    derived = schedule.beam_at(1, 1)
    np.testing.assert_allclose(derived.coherencies[0] @ derived.k_in, 0, atol=1e-14)
    np.testing.assert_allclose(np.linalg.eigvalsh(derived.coherencies[0]), [0., 0., 1.], atol=1e-14)
    values = 1 + (schedule.nodes_eV-2400.)*schedule.angular_offsets_rad[..., 1]
    average, coverage = schedule.average_intensity(values)
    np.testing.assert_allclose(average, .4*(1-3*.007)+.6*(1+2*.03), atol=1e-15)
    assert np.allclose(coverage, 1.)
    mask = np.array([[False, True], [False, False]])
    observed, mass = schedule.average_intensity(values, valid=mask)
    np.testing.assert_allclose(mass, [.6, 0.])
    assert observed[0] == pytest.approx(.6*values[0, 1]) and np.isnan(observed[1])


def test_rectangular_footprint_and_matched_dose():
    a, b = (IlluminationSchedule(Beam.grazing(1.6, pol), EnergySchedule([2476., 2477.6, 2476.]))
            for pol in "sp")
    opts = dict(beam_height_mm=.35, sample_length_mm=4.0, beam_width_mm=.5, irradiated_mass_kg=3e-7)
    exposures = np.array([.2, .7, .4])
    s = a.dose(exposures, photon_flux_hz=5e10, absorption_fraction=.6, **opts)
    p = b.dose(exposures, photon_flux_hz=5e10, absorption_fraction=.3, **opts)
    equal = b.dose(exposures, photon_flux_hz=1e11, absorption_fraction=.3, **opts)
    fraction = min(1., 4.*np.sin(np.deg2rad(1.6))/.35)
    np.testing.assert_allclose(s.intercepted_fraction, fraction)
    expected = exposures*5e10*fraction*.6*np.array([2476., 2477.6, 2476.])*1.602176634e-19
    np.testing.assert_allclose(s.cumulative_dose_Gy, np.cumsum(expected)/3e-7, rtol=1e-10)
    np.testing.assert_allclose(equal.absorbed_dose_Gy, s.absorbed_dose_Gy, rtol=1e-10)
    np.testing.assert_allclose(p.incident_weight, s.incident_weight, rtol=0)
    np.testing.assert_allclose(p.absorbed_dose_Gy, s.absorbed_dose_Gy/2, rtol=1e-10)
    with pytest.raises(ValueError, match="calibration"):
        b.dose(exposures, monitor=445., absorption_fraction=.3, **opts)
