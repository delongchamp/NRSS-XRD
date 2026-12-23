"""Independent controls with targets from build packet specification 06."""

import itertools

import numpy as np
import pytest

pytestmark = pytest.mark.validation
AMP_RTOL = 1e-10
INT_ATOL = 1e-11


def test_A01_thomson_projector():
    angles = np.linspace(0, np.pi, 100)
    for theta in angles:
        out_p = np.array([np.cos(theta), 0, -np.sin(theta)])
        out_s = np.array([0, 1, 0])
        incident = np.eye(3)[:2].T
        jones = np.stack([out_p, out_s]) @ incident
        assert jones[1, 0] == 0
        assert jones[0, 1] == 0
        assert np.sum(abs(jones) ** 2) / 2 == pytest.approx((1 + np.cos(theta) ** 2) / 2, abs=INT_ATOL)


def test_A02_rejects_wrong_sign_and_false_zero():
    for mutual in (0, 0.5, 1):
        amplitudes = np.array([[1, 1], [1, -1]])
        matrix = np.array([[1, mutual], [mutual, 1]])
        expected = [2 + 2 * mutual, 2 - 2 * mutual]
        np.testing.assert_allclose(np.sum((amplitudes @ matrix) * amplitudes, axis=1), expected, atol=INT_ATOL)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose([0, 4], [4, 0], atol=INT_ATOL)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose([4, 1e-7], [4, 0], atol=INT_ATOL)


def test_A03_screw_odd_order_tensor_survives_scalar_extinction():
    screw = np.diag([-1, 1, -1])
    tensor = np.eye(3, dtype=complex)
    tensor[0, 1] = tensor[1, 0] = 0.15 - 0.2j
    odd = tensor - screw @ tensor @ screw.T
    expected = np.zeros((3, 3), dtype=complex)
    expected[0, 1] = expected[1, 0] = 0.3 - 0.4j
    np.testing.assert_allclose(odd, expected, atol=AMP_RTOL)


def test_A04_rejects_mean_amplitude_averaging():
    fields = np.cos(np.arange(720) * np.pi / 360) ** 2
    np.testing.assert_allclose([fields.mean() ** 2, np.mean(fields**2), np.mean([1, 0])], [0.25, 0.375, 0.5])
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(fields.mean() ** 2, np.mean(fields**2), atol=INT_ATOL)


def test_A05_sphere_and_ring():
    nodes, weights = np.polynomial.legendre.leggauss(32)
    np.testing.assert_allclose([weights @ nodes**2 / 2, weights @ nodes**4 / 2], [1 / 3, 1 / 5])
    rng = np.random.default_rng(703)
    phi = np.arange(191) * 2 * np.pi / 191
    for cosine in rng.uniform(-1, 1, 40):
        n = 0.8
        dot = n * cosine + np.sqrt((1 - n * n) * (1 - cosine * cosine)) * np.sin(phi)
        observed = np.mean(1 + 1.3 * (3 * dot**2 - 1) / 2)
        target = 1 + 1.3 * (3 * n**2 - 1) * (3 * cosine**2 - 1) / 4
        assert observed == pytest.approx(target, abs=INT_ATOL)


def test_A06_nine_node_roll():
    rng = np.random.default_rng(33)
    components = rng.normal(size=3) + 1j * rng.normal(size=3)

    def intensity(phi):
        c, s = np.cos(phi), np.sin(phi)
        return abs(components[0] * c**2 + components[1] * s**2 + 2 * components[2] * c * s) ** 2

    coefficients = np.fft.fft(intensity(np.arange(9) * 2 * np.pi / 9)) / 9
    phi = rng.uniform(0, 2 * np.pi, 4096)
    weights = np.exp(6 * np.cos(phi - 0.53) - 0.7 * np.sin(8 * phi))
    weights /= weights.sum()
    moments = np.exp(1j * np.outer(np.arange(1, 5), phi)) @ weights
    assert coefficients[0].real + 2 * np.real(coefficients[1:5] @ moments) == pytest.approx(
        weights @ intensity(phi), abs=INT_ATOL
    )
    for size in (5, 6, 720):
        assert intensity(np.arange(size) * 2 * np.pi / size).mean() == pytest.approx(coefficients[0].real)


def test_A07_coherent_plane_limits():
    q = np.arange(0.31, 5.8, 0.11)
    for n in (1, 2, 11, 63):
        separation = np.arange(n)[:, None] - np.arange(n)
        counts = np.arange(1, n)
        for length in (0.01, 1, 2.5, np.inf):
            pair = np.exp(-0.5 * (separation / length) ** 2)
            observed = np.cos(q[:, None, None] * separation)[:, :, :] * pair
            result = n + 2 * np.cos(np.outer(q, counts)) @ ((n - counts) * np.exp(-0.5 * (counts / length) ** 2))
            np.testing.assert_allclose(observed.sum(axis=(1, 2)) / n**2, result / n**2, atol=INT_ATOL)


def test_A08_disorder_at_first_order():
    masks = np.array(list(itertools.product([-1, 1], repeat=8)))
    factors = 1 + (0.6 + 0.8j) * masks
    sums = factors.sum(axis=1)
    measured = [abs(sums.mean()) ** 2, np.mean(abs(sums) ** 2), np.mean(abs(sums[[0, -1]]) ** 2)]
    np.testing.assert_allclose(measured, [64, 72, 128], atol=INT_ATOL)


def test_A09_finite_powder():
    q = np.arange(0, 20, 0.25)
    cosine, weights = np.polynomial.legendre.leggauss(96)
    numerical = abs(1 + np.exp(1j * np.outer(q, cosine))) ** 2 @ (weights / 2)
    np.testing.assert_allclose(numerical, 2 + 2 * np.sinc(q / np.pi), atol=INT_ATOL)
