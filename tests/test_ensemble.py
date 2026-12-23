"""Independent registration, Hermitian sufficient statistics and masked populations."""

import numpy as np
import pytest

from NRSS_XRD import Ensemble, coherent_sum


def test_ensemble_gram_and_coherent_registration():
    random = np.random.default_rng(36)
    basis = random.normal(size=(4, 3, 2)) + 1j * random.normal(size=(4, 3, 2))
    complex_coefficients = [0.4+0.5j, 0.3-0.9j]
    mask = np.ones(basis.shape[:-1], bool)
    mask[1:3, 1] = False
    mask[:, 2] = False
    phases = random.normal(size=basis.shape[:2])
    shifted = basis * np.exp(1j * phases)[..., None]
    ensemble = Ensemble([1., 3., 2., 4.])
    direct, support = ensemble.intensity(abs(basis @ complex_coefficients)**2, valid=mask)
    shifted_i, _ = ensemble.intensity(abs(shifted @ complex_coefficients)**2, valid=mask)
    np.testing.assert_allclose(direct, shifted_i, atol=1e-14)
    gram, coverage = ensemble.gram(basis, valid=mask)
    np.testing.assert_allclose(gram, gram.conj().swapaxes(-1, -2), atol=1e-15)
    np.testing.assert_allclose(coverage, [1., .5, 0.])
    from_gram = np.asarray(complex_coefficients).conj() @ gram @ complex_coefficients
    np.testing.assert_allclose(from_gram[:2], direct[:2], atol=1e-14)
    assert np.isnan(direct[2]) and support[2] == 0
    registered, valid = coherent_sum(shifted @ complex_coefficients, registration_phase_rad=-phases, valid=mask)
    np.testing.assert_allclose(registered[0], sum(basis[:, 0] @ complex_coefficients), atol=1e-14)
    np.testing.assert_array_equal(valid, [True, False, False])
    with pytest.raises(ValueError, match="explicitly include"):
        coherent_sum(basis @ complex_coefficients, registration_phase_rad=0.)
