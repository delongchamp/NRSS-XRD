"""Boundary cases for reference and population reductions."""

import numpy as np
import pytest

from NRSS_XRD import Beam, EnergySchedule, Ensemble, IlluminationSchedule
from NRSS_XRD._normalization import reference_ratio
from NRSS_XRD._pixel_convergence import PIXEL_ABSOLUTE_TOLERANCE, successive_passes
from NRSS_XRD.backends import resolve_backend


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_reference_ratio_masks_support_and_preserves_native_dtype(backend):
    medium = resolve_backend(backend)
    energies = np.array([2400., 2500., 2500.])
    powers = np.array([[[2., 0.], [4., 1.]], [[4., np.nan], [1., 2.]],
                       [[6., 3.], [2., np.nan]]], dtype=np.float32)
    valid = np.array([[[True], [False]], [[False], [True]], [[True], [True]]])
    expected = np.full_like(powers, np.nan)
    expected[[0, 2], 0, 0] = [1, 3]
    with medium.context():
        xp = medium.xp
        native, mask = xp.asarray(powers), xp.asarray(valid)
        result = reference_ratio(xp, native, energies, 2400., valid=mask)
        assert isinstance(result, xp.ndarray) and result.dtype == native.dtype
        np.testing.assert_array_equal(medium.to_host(result), expected)
        for reference in (2399., 2500.):
            with pytest.raises(ValueError, match="exactly once"):
                reference_ratio(xp, native, energies, reference)


def test_pixel_tolerance_requires_two_successive_passes_in_all_channels():
    stable = 0
    current = np.array([20., 1e-13])
    for weak, expected in [(0., 1), (1e-13, 0), (1e-14, 1), (0., 2)]:
        stable = successive_passes(stable, current, np.array([1e-8, weak]),
                                  PIXEL_ABSOLUTE_TOLERANCE, 1e-6)
        assert stable == expected


def test_missing_population_mass_and_zero_weight_nan_semantics():
    energy = EnergySchedule([2477.6, 2477.6], bandwidth_sigma_eV=.04, quadrature_order=2)
    light = IlluminationSchedule(Beam(), energy)
    values = np.array([[[4., np.nan], [np.nan, np.nan]], [[4., 2.], [4., 2.]]])
    keep = np.isfinite(values)
    expected = [[2., np.nan], [4., 2.]]
    mass = [[.5, 0.], [1., 1.]]
    for schedule in (energy, light):
        result, coverage = schedule.average_intensity(values, valid=keep)
        np.testing.assert_allclose(result, expected)
        np.testing.assert_allclose(coverage, mass)
    result, coverage = Ensemble([1, 1]).intensity(values.transpose(1, 0, 2), valid=keep.transpose(1, 0, 2))
    np.testing.assert_allclose(result, expected)
    np.testing.assert_allclose(coverage, mass)

    live = IlluminationSchedule(Beam(), EnergySchedule([2477.6]), angular_offsets_rad=[[0, 0], [.01, 0]],
                                weights=[1, 0])
    result, coverage = live.average_intensity([[4., np.nan]])
    np.testing.assert_array_equal(result, [4.])
    np.testing.assert_array_equal(coverage, [1.])
    # Ensemble validates every unmasked member, even a zero-weight one.
    with pytest.raises(ValueError, match="finite"):
        Ensemble([1, 0]).intensity([4., np.nan])
    with pytest.raises(ValueError, match="nonnegative"):
        Ensemble([1, -1])
    with pytest.raises(ValueError, match="positive total"):
        IlluminationSchedule(Beam(), energy, weights=[0])
