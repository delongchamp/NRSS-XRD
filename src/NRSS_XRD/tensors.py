"""E1–E1 tensor basis and second-moment constructions."""

import numpy as np

from .conventions import frozen, real_array, unit_vector


def dipole_moment(directions, weights):
    """Sum w u uᵀ over unit dipoles, preserving total oscillator weight."""
    vectors = real_array(directions, "directions")
    weights = real_array(weights, "weights")
    if vectors.ndim != 2 or vectors.shape[1] != 3 or weights.shape != (len(vectors),):
        raise ValueError("directions must have shape (N, 3) with N oscillator weights")
    if np.any(weights < 0) or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-12, rtol=0):
        raise ValueError("dipoles must be unit vectors with nonnegative weights")
    return frozen(np.einsum("a,ai,aj->ij", weights, vectors, vectors))


def uniaxial_Q(axis, S):
    """Return a trace-free second-moment Q from an axis and S in [-1/2, 1]."""
    value = real_array(S, "S")
    if value.ndim != 0 or not -0.5 <= value <= 1:
        raise ValueError("S must be a scalar in [-1/2, 1]")
    vector = unit_vector(axis, "axis")
    return frozen(value * (3 * np.outer(vector, vector) - np.eye(3)) / 2)


def moment_from_Q(Q, weight):
    """Recover weighted T = W(2Q + I)/3 and validate the physical moment."""
    tensor = real_array(Q, "Q")
    population = real_array(weight, "weight")
    if (
        tensor.shape != (3, 3) or not np.allclose(tensor, tensor.T, atol=1e-12, rtol=0)
        or not np.isclose(np.trace(tensor), 0, atol=1e-12, rtol=0)
    ):
        raise ValueError("Q must be a symmetric trace-free 3 by 3 tensor")
    if population.ndim != 0 or population < 0:
        raise ValueError("weight must be a nonnegative scalar")
    moment = (2 * tensor + np.eye(3)) / 3
    if np.any(np.linalg.eigvalsh(moment) < -1e-12):
        raise ValueError("Q must have a positive semidefinite orientation moment")
    return frozen(population * moment)


def combine_tensors(isotropic, coefficients, basis):
    """Contract independent coefficients against symmetric Cartesian tensor bases."""
    coefficients = np.asarray(coefficients)
    bases = np.asarray(basis)
    background = np.asarray(isotropic)
    if bases.ndim != 3 or bases.shape[1:] != (3, 3) or coefficients.shape != background.shape + (len(bases),):
        raise ValueError("coefficients need a final basis axis and one isotropic value per preceding index")
    if not np.all(np.isfinite(bases)) or not np.allclose(bases, bases.swapaxes(-1, -2), atol=1e-12, rtol=0):
        raise ValueError("basis must be finite and complex symmetric")
    return frozen(background[..., None, None] * np.eye(3) + np.einsum("...a,aij->...ij", coefficients, bases))
