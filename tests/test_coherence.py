from itertools import product

import numpy as np
import pytest

from NRSS_XRD import GaussianCoherence, binary_occupation_intensity, partially_coherent_intensity


def test_coherence_chain_closed_form_and_limits():
    count = 11
    spacing = 2.0
    length = 4.0
    q = np.linspace(0.0, 2.1, 27)
    indices = np.arange(count)
    positions = np.column_stack((indices * spacing, np.zeros((count, 2))))
    amplitudes = np.exp(-1j * np.outer(q, positions[:, 0]))
    lags = indices[1:]
    expected = count + 2 * (np.cos(np.outer(q * spacing, lags)) @ (
        (count - lags) * np.exp(-0.5 * (lags * spacing / length) ** 2)
    ))
    model = GaussianCoherence(length)
    actual = partially_coherent_intensity(amplitudes, beam=model.matrix(positions))
    np.testing.assert_allclose(actual, expected, atol=3e-14)
    coherent = partially_coherent_intensity(amplitudes, beam=GaussianCoherence(np.inf).matrix(positions))
    np.testing.assert_allclose(coherent, abs(amplitudes.sum(axis=1)) ** 2, atol=5e-14)
    np.testing.assert_allclose(coherent[0], count**2)
    independent = partially_coherent_intensity(amplitudes, beam=GaussianCoherence(0.01).matrix(positions))
    np.testing.assert_allclose(independent, count)


def test_coherence_reciprocal_quadrature_and_dimer():
    angle = np.pi / 6
    axes = [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    beam = GaussianCoherence([3.0, 4.0, np.inf], axes=axes)
    specimen = GaussianCoherence(1.5)
    positions = np.array([[0, 0, 0], [1.5, 0.4, 0.2]])
    q = np.array([[0.3, -0.2, 0.05], [-0.3, 0.2, -0.05]])
    factors = np.array([1 + 2j, 0.7 - 0.6j])
    amplitudes = factors * np.exp(-1j * q @ positions.T)
    beam_matrix = beam.matrix(positions)
    specimen_matrix = specimen.matrix(positions)
    expected = sum(abs(factors) ** 2) + 2 * (amplitudes[:, 0].conj() * amplitudes[:, 1]).real * (
        beam_matrix[0, 1] * specimen_matrix[0, 1]
    )
    np.testing.assert_allclose(partially_coherent_intensity(amplitudes, beam=beam_matrix, specimen=specimen_matrix), expected)
    direct = partially_coherent_intensity(amplitudes, beam=beam_matrix)
    np.testing.assert_allclose(beam.reciprocal_intensity(positions, factors, q, order=10), direct, atol=2e-13)
    assert GaussianCoherence(np.inf).reciprocal_intensity(positions, factors, q[0]) == pytest.approx(abs(amplitudes[0].sum()) ** 2)
    assert np.linalg.eigvalsh(beam_matrix).min() > 0
    with pytest.raises(ValueError, match="positive semidefinite"):
        partially_coherent_intensity(amplitudes, specimen=[[1, 1.2], [1.2, 1]])
    np.testing.assert_allclose(partially_coherent_intensity([1, 1j], beam=[[1, 0.3j], [-0.3j, 1]]), 2.6)


def test_coherence_occupation_anchor_and_markov_enumeration():
    cells = 8
    ion = 0.6 + 0.8j
    base = cells * (1 + ion)
    increment = np.full(cells, -2 * ion)
    states = np.array(list(product((0, 1), repeat=cells)))
    possible = abs(base + states @ increment) ** 2
    np.testing.assert_allclose(abs(base + 0.5 * increment.sum()) ** 2, 64)
    np.testing.assert_allclose(binary_occupation_intensity(base, increment, 0.5), 72)
    np.testing.assert_allclose(possible.mean(), 72)
    np.testing.assert_allclose(binary_occupation_intensity(base, increment, 0.5, lag_one_correlation=1), 128)
    np.testing.assert_allclose(possible[[0, -1]].mean(), 128)
    p, rho = 0.35, 0.45
    p_after = p + rho * (states[:, :-1] - p)
    weights = np.where(states[:, 0], p, 1 - p) * np.prod(np.where(states[:, 1:], p_after, 1 - p_after), axis=1)
    np.testing.assert_allclose(binary_occupation_intensity(base, increment, p, lag_one_correlation=rho), weights @ possible)
    with pytest.raises(ValueError, match="incompatible"):
        binary_occupation_intensity(base, increment, p, lag_one_correlation=-0.9)
