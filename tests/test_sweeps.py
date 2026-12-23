import numpy as np
import pytest

from NRSS_XRD import disjoint_mixtures, forward_sweep, sensitivity_rank, weighted_residuals


def test_sweeps_chunking_mask_and_scaled_rank():
    parameters = {"position": np.arange(5), "size": [4, 3, 2, 1, 0]}
    outputs = list(forward_sweep(parameters, lambda batch: batch["position"][:, None] + batch["size"][:, None], chunk_size=2))
    assert [selection for selection, _ in outputs] == [slice(0, 2), slice(2, 4), slice(4, 5)]
    np.testing.assert_array_equal(np.concatenate([values for _, values in outputs]), np.full((5, 1), 4))
    residuals = weighted_residuals([5, np.nan, 9], [3, 4, 5], [1, 0, 2], valid=[True, False, True])
    np.testing.assert_allclose(residuals, [2, np.nan, 2])
    with pytest.raises(ValueError, match="positive uncertainty"):
        weighted_residuals([2], [3], [0])
    singular, rank = sensitivity_rank([[1, 2], [2, 4], [4, 8]])
    assert rank == 1 and singular[1] < singular[0] * 1e-10


def test_sweeps_disjoint_normalized_mixtures_and_held_out():
    curves = np.array([[2, 4, 6], [3, 12, 9], [1, 3, 3]])
    masses, profiles = disjoint_mixtures(curves)
    np.testing.assert_allclose(profiles[0], profiles[1])
    np.testing.assert_allclose(masses.sum(axis=1), 1)
    np.testing.assert_array_equal(masses[0] * masses[1], 0)
    raw = curves / curves[:, :1]
    number_mass = masses / curves[:, 0]
    number_mass /= number_mass.sum(axis=1, keepdims=True)
    expected = number_mass @ curves
    np.testing.assert_allclose(expected / expected[:, :1], masses @ raw)
    held_out = masses @ [0.1, 0.5, 0.8]
    assert np.ptp(held_out) > 0.25
    with pytest.raises(ValueError, match="disjoint mixture"):
        disjoint_mixtures([[1, 2], [1, 1]])
