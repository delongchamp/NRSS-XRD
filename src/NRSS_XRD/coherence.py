"""Positive semidefinite pair coherence and stationary binary site disorder."""

from dataclasses import dataclass
from itertools import product
from operator import index

import numpy as np
from scipy.special import roots_hermitenorm

from .conventions import frozen, real_array


def _vectors(value, name):
    vectors = real_array(value, name)
    if not vectors.ndim or vectors.shape[-1] != 3:
        raise ValueError(f"{name} must have three Cartesian components")
    return vectors


@dataclass(frozen=True, slots=True, eq=False, init=False)
class GaussianCoherence:
    """Gaussian real-space correlation with principal lengths in Å.

    Columns of ``axes`` give the orthonormal Cartesian principal axes. A
    positive infinite length represents full coherence along that axis.
    """

    lengths_A: np.ndarray
    axes: np.ndarray

    def __init__(self, lengths_A, *, axes=None):
        lengths = np.asarray(lengths_A, dtype=float)
        if lengths.ndim == 0:
            lengths = np.repeat(lengths, 3)
        if lengths.shape != (3,) or np.any(np.isnan(lengths) | (lengths <= 0)):
            raise ValueError("provide one or three positive coherence lengths in Å")
        basis = np.eye(3) if axes is None else real_array(axes, "coherence axes")
        if basis.shape != (3, 3) or not np.allclose(basis.T @ basis, np.eye(3), atol=1e-12, rtol=0):
            raise ValueError("coherence axes must be three orthonormal columns")
        object.__setattr__(self, "lengths_A", frozen(lengths))
        object.__setattr__(self, "axes", frozen(basis))

    def correlation(self, separation_A):
        """Evaluate the real coherence on Cartesian separations."""
        local = _vectors(separation_A, "separations") @ self.axes
        with np.errstate(over="ignore"):
            return np.exp(-0.5 * np.sum((local / self.lengths_A) ** 2, axis=-1))

    def matrix(self, positions_A):
        """Build the dense direct-reference matrix for a finite set of sites."""
        positions = _vectors(positions_A, "positions")
        if positions.ndim != 2 or len(positions) == 0:
            raise ValueError("positions must have shape (N, 3) with at least one site")
        return self.correlation(positions[:, None] - positions[None, :])

    def reciprocal_intensity(self, positions_A, factors, q_Ainv, *, order=12):
        """Convolve the coherent intensity over Gaussian reciprocal offsets.

        Factors are a fixed complex scalar per site across the quadrature.
        Increase ``order`` to verify convergence for the domain and lengths.
        """
        positions = _vectors(positions_A, "positions")
        q = _vectors(q_Ainv, "q")
        amplitudes = np.asarray(factors, dtype=complex)
        if positions.ndim != 2 or not len(positions) or amplitudes.shape != positions.shape[:1]:
            raise ValueError("provide one scattering factor for each site")
        if np.any(~np.isfinite(amplitudes)) or isinstance(order, bool) or index(order) < 1:
            raise ValueError("factors must be finite and quadrature order must be positive")
        nodes, weights = roots_hermitenorm(index(order))
        active = np.flatnonzero(np.isfinite(self.lengths_A))
        weights /= np.sqrt(2 * np.pi)
        phased = amplitudes * np.exp(-1j * (q @ positions.T))
        result = np.zeros(q.shape[:-1])
        for combination in product(range(len(nodes)), repeat=len(active)):
            selection = np.asarray(combination, dtype=int)
            shift = self.axes[:, active] @ (nodes[selection] / self.lengths_A[active])
            amplitude = phased @ np.exp(-1j * (positions @ shift))
            result += abs(amplitude) ** 2 * np.prod(weights[selection])
        return result


def _physical_kernel(kernel, count, name):
    values = np.asarray(kernel, dtype=complex)
    if values.shape != (count, count) or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} coherence must be a finite N by N matrix")
    if not np.allclose(values, values.conj().T, atol=1e-12, rtol=0):
        raise ValueError(f"{name} coherence must be Hermitian")
    if not np.allclose(values.diagonal(), 1, atol=1e-12, rtol=0):
        raise ValueError(f"{name} coherence must have a unit diagonal")
    if np.linalg.eigvalsh(values)[0] < -1e-12 * count:
        raise ValueError(f"{name} coherence must be positive semidefinite")
    return values


def partially_coherent_intensity(site_amplitudes, *, beam=None, specimen=None):
    """Contract unit-diagonal physical beam and specimen kernels with phased sites.

    The final amplitude axis is site. Sum Γ[i,j] A[i] conj(A[j]) with
    independent beam and specimen matrices combined entrywise. An omitted
    kernel is fully coherent.
    """
    amplitudes = np.asarray(site_amplitudes, dtype=complex)
    if amplitudes.ndim == 0 or not amplitudes.shape[-1] or not np.all(np.isfinite(amplitudes)):
        raise ValueError("provide finite amplitudes with a nonempty final site axis")
    if beam is None and specimen is None:
        return abs(amplitudes.sum(axis=-1)) ** 2
    count = amplitudes.shape[-1]
    beam_kernel = 1 if beam is None else _physical_kernel(beam, count, "beam")
    specimen_kernel = 1 if specimen is None else _physical_kernel(specimen, count, "specimen")
    kernel = beam_kernel * specimen_kernel
    intensity = np.einsum("...i,ij,...j->...", amplitudes, kernel, amplitudes.conj()).real
    return np.maximum(intensity, 0)


def binary_occupation_intensity(base_amplitude, occupied_increment, probability, *, lag_one_correlation=0):
    """Intensity for a stationary binary Markov chain over the final site axis.

    Supply the complex total for the all-zero configuration as
    ``base_amplitude``. Each entry of ``occupied_increment`` is the phased
    change on switching that cell from zero to one. The two states can
    be vacant and occupied, or left and right at fixed loading. The last
    axis must follow the spatial sequence. Leading axes can represent
    energies, rays and projected polarization channels.

    The stationary state-one probability is p. The lag-m covariance
    is p(1-p) times rho**m with rho = lag_one_correlation. Zero gives
    independent cells, one gives a mixture of the two uniform domains
    and negative values favor alternation. The result includes the
    mean-density intensity and the variance. This NumPy calculation
    assumes a coherent chain and returns one power per leading index.
    Add independent outgoing polarization powers after this call.
    """
    increment = np.asarray(occupied_increment, dtype=complex)
    base = np.asarray(base_amplitude, dtype=complex)
    p = float(probability)
    correlation = float(lag_one_correlation)
    if increment.ndim == 0 or not increment.shape[-1] or np.any(~np.isfinite(increment)) or np.any(~np.isfinite(base)):
        raise ValueError("provide finite unoccupied and occupied-increment amplitudes")
    if not 0 <= p <= 1 or not -1 <= correlation <= 1:
        raise ValueError("probability and lag-one correlation are outside their domains")
    mean = abs(base + p * increment.sum(axis=-1)) ** 2
    if p in (0, 1):
        return mean
    minimum = -min(p / (1 - p), (1 - p) / p)
    if correlation < minimum:
        raise ValueError("lag-one correlation is incompatible with stationary probability")
    if correlation == 0:
        variance = np.sum(abs(increment) ** 2, axis=-1)
    else:
        cells = np.arange(increment.shape[-1])
        covariance = correlation ** np.abs(cells[:, None] - cells[None, :])
        variance = np.einsum("...i,ij,...j->...", increment.conj(), covariance, increment).real
    return mean + p * (1 - p) * np.maximum(variance, 0)
