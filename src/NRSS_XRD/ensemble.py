"""Explicitly weighted independent populations and phase-registered groups."""

from dataclasses import dataclass

import numpy as np

from .conventions import frozen, real_array


def probabilities(weights, count):
    """Validate nonnegative finite masses and normalize once across all members."""
    raw = np.ones(count) if weights is None else real_array(weights, "weights")
    total = raw.sum()
    if raw.shape != (count,) or np.any(raw < 0) or not np.isfinite(total) or total <= 0:
        raise ValueError("provide one nonnegative mass per member with positive finite total")
    return raw / total, float(total)


def _support(mask, shape):
    valid = np.ones(shape, bool) if mask is None else np.asarray(mask)
    if valid.shape != shape or valid.dtype.kind != "b":
        raise ValueError("valid must give a boolean mask for all members and observations")
    return valid


@dataclass(frozen=True, slots=True, eq=False, init=False)
class Ensemble:
    """Independent intensity populations for arrays with a leading member axis."""

    weights: np.ndarray
    input_weight_sum: float

    def __init__(self, weights):
        masses = real_array(weights, "weights")
        if masses.ndim != 1:
            raise ValueError("ensemble weights must be a one-dimensional array")
        normalized, total = probabilities(masses, len(masses))
        object.__setattr__(self, "weights", frozen(normalized))
        object.__setattr__(self, "input_weight_sum", total)

    def intensity(self, members, *, valid=None):
        """Apply the stored probability masses once and return intensity and coverage."""
        values = np.asarray(members)
        if values.ndim < 1 or len(values) != len(self.weights) or values.dtype.kind not in "fiu":
            raise ValueError("members must be real intensities with the leading member axis")
        present = _support(valid, values.shape)
        if np.any(~np.isfinite(values[present])) or np.any(values[present] < 0):
            raise ValueError("valid member intensities must be finite and nonnegative")
        coverage = np.einsum("m,m...->...", self.weights, present)
        intensity = np.einsum("m,m...->...", self.weights, np.where(present, values, 0))
        return np.where(coverage > 0, intensity, np.nan), coverage

    def gram(self, basis, *, valid=None):
        """Prepare a Hermitian quadratic form over member amplitudes for reweighted coefficients.

        The first axis is member and the last is coefficient. Return the
        matrix on the intermediate observation axes and the retained mass.
        If a coefficient vector is c, its intensity is c† G c.
        """
        values = np.asarray(basis)
        if values.ndim < 2 or len(values) != len(self.weights) or values.dtype.kind not in "fiuc":
            raise ValueError("basis must have member and coefficient axes of complex amplitudes")
        present = _support(valid, values.shape[:-1])
        if np.any(~np.isfinite(values[present])):
            raise ValueError("valid basis amplitudes must be finite")
        clean = np.where(present[..., None], values, 0)
        matrix = np.einsum("m,m...i,m...j->...ij", self.weights, clean.conj(), clean)
        coverage = np.einsum("m,m...->...", self.weights, present)
        return matrix, coverage


def coherent_sum(amplitudes, *, registration_phase_rad, amplitude_weights=None, valid=None):
    """Register and coherently add complex amplitudes over a leading member axis.

    ``registration_phase_rad`` is explicit and broadcasts over amplitudes.
    Its phasor multiplies each member as exp(i phase). ``amplitude_weights``
    is an optional complex weight per member. Missing support masks the whole
    observation whenever any nonzero-weight member is required there.
    """
    values = np.asarray(amplitudes)
    if values.ndim < 1 or not len(values) or values.dtype.kind not in "fiuc":
        raise ValueError("amplitudes must include one or more registered members")
    phase = real_array(registration_phase_rad, "registration phase")
    if phase.shape == (len(values),):
        phase = phase.reshape((len(values),) + (1,) * (values.ndim - 1))
    if phase.ndim == 0 or phase.shape[0] != len(values):
        raise ValueError("registration phase must explicitly include every member")
    phase = np.broadcast_to(phase, values.shape)
    factors = np.ones(len(values)) if amplitude_weights is None else np.asarray(amplitude_weights)
    if factors.shape != (len(values),) or factors.dtype.kind not in "fiuc" or np.any(~np.isfinite(factors)) or not np.any(factors):
        raise ValueError("amplitude_weights must have one finite entry per member and at least one nonzero weight")
    present = _support(valid, values.shape)
    if np.any(~np.isfinite(values[present])):
        raise ValueError("valid amplitudes must be finite")
    mask = np.all(present[factors != 0], axis=0)
    total = np.einsum("m,m...->...", factors, np.where(present, values, 0) * np.exp(1j * phase))
    return np.where(mask, total, np.nan), mask
