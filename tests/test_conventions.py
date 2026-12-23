import numpy as np
import pytest

from NRSS_XRD.conventions import (
    cartesian_A,
    d_spacing_A,
    diffraction_phase,
    electron_factor,
    from_positive_phase,
    length_A,
    passive_index,
    reciprocal_A,
    reciprocal_vectors,
    rotation,
    wavelength_A,
)


def test_signed_complex_dimer_and_conversion():
    q = np.array([[1., 0, 0], [-1., 0, 0]])
    positions = np.array([[0, 0, 0], [np.pi / 2, 0, 0]])
    factors = electron_factor([1, 0], [0, -1])
    amplitude = diffraction_phase(q, positions) @ factors
    np.testing.assert_allclose(amplitude, [2, 0], atol=1e-14)
    np.testing.assert_allclose(abs(amplitude) ** 2, [4, 0], atol=1e-14)
    other_convention = np.exp(1j * (q @ positions.T)) @ [1, -1j]
    np.testing.assert_allclose(amplitude, from_positive_phase(other_convention), atol=1e-14)
    np.testing.assert_array_equal(from_positive_phase([1, 1j, 0]), [1, -1j, 0])
    shift = np.array([0.37, 0.2, -0.1])
    np.testing.assert_allclose(
        diffraction_phase(q, positions + shift) @ factors,
        amplitude * np.exp(-1j * (q @ shift)),
        atol=1e-14,
    )


def test_passive_slab_and_units():
    wavelength = wavelength_A(12398.419843320026)
    assert wavelength == 1
    n = passive_index(0.07, 0.01)
    propagated = np.exp(2j * np.pi / wavelength * n * length_A(1, "nm"))
    assert abs(propagated) ** 2 == pytest.approx(np.exp(-0.4 * np.pi))
    assert reciprocal_A(30, "nm^-1") == 3
    with pytest.raises(ValueError, match="beta"):
        passive_index(0, -0.01)


def test_oblique_cell_and_active_rotation():
    cell = np.array([[2, 1, 0], [0, 3, 0], [0, 0, 4]])
    np.testing.assert_allclose(cartesian_A(cell, [1, 0, 0]), [2, 0, 0])
    np.testing.assert_allclose(reciprocal_vectors(cell, [1, 0, 0]), np.pi * np.array([1, -1 / 3, 0]))
    assert d_spacing_A(cell, [1, 0, 0]) == pytest.approx(6 / np.sqrt(10))
    rot = rotation([0, 0, 1], 90)
    np.testing.assert_allclose(rot @ [1, 0, 0], [0, 1, 0], atol=1e-15)
    np.testing.assert_allclose(rot @ rot.T, np.eye(3), atol=1e-15)
    with pytest.raises(ValueError, match="right-handed"):
        d_spacing_A(-cell, [1, 0, 0])
