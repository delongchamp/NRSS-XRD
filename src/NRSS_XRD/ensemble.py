"""Explicitly weighted independent populations and phase-registered groups."""

from dataclasses import dataclass

import numpy as np

from .conventions import frozen, real_array


def _species_inputs(positions_A, species, q_lab_Ainv, factors):
    positions = tuple(frozen(real_array(value, "site positions")) for value in positions_A)
    labels = tuple(frozen(value) for value in species)
    q = frozen(real_array(q_lab_Ainv, "q_lab_Ainv"))
    spectra = np.asarray(factors)
    if (q.ndim != 2 or q.shape[1] != 3 or not len(q) or spectra.ndim != 2
            or not all(spectra.shape) or spectra.dtype.kind not in "fciu" or not np.isfinite(spectra).all()):
        raise ValueError("supply ordered Cartesian q rows and a finite energy-by-species response")
    spectra = frozen(spectra.astype(np.complex128))
    for xyz, label in zip(positions, labels, strict=True):
        if (xyz.ndim != 2 or xyz.shape != (len(label), 3) or not len(xyz) or label.ndim != 1
                or label.dtype.kind not in "iu" or np.any((label < 0) | (label >= spectra.shape[1]))):
            raise ValueError("each member needs Cartesian positions and one zero-based species index per site")
    return positions, labels, q, spectra


def _species_scope(medium, weights, inputs, workspace_bytes, return_amplitudes):
    from .layered_scattering import _array_identity
    from .qualification import recipe_scope, stable_digest

    positions, groups, q, spectra = inputs
    geometry = stable_digest({"q": _array_identity(q), "members": [
        (_array_identity(xyz), _array_identity(label)) for xyz, label in zip(positions, groups, strict=True)
    ]})
    response = stable_digest((_array_identity(spectra), _array_identity(weights)))
    observable = "ensemble_signed_species_amplitudes" if return_amplitudes else "ensemble_signed_species_power"
    return recipe_scope(medium.name, dict(device=medium.device, precision="complex128", phase_cache=False,
                                          workspace_bytes=workspace_bytes), observable, geometry, response)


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

    def signed_species_scope(self, positions_A, species, q_lab_Ainv, factors, *,
                             backend="numpy", device=None, workspace_bytes=256*2**20, return_amplitudes=False):
        """Fingerprint one finite ensemble, signed ray order and scalar spectrum."""
        from .backends import resolve_backend

        inputs = _species_inputs(positions_A, species, q_lab_Ainv, factors)
        return _species_scope(resolve_backend(backend, device), self.weights, inputs, workspace_bytes, return_amplitudes)

    def signed_species_power(self, positions_A, species, q_lab_Ainv, factors, *,
                             backend="numpy", device=None, workspace_bytes=256*2**20, recipe="species_scalar",
                             recipe_registry=None, return_amplitudes=False):
        """Solve finite scalar members at each ordered ±q and average their powers.

        Positions and q are Cartesian in Å and Å⁻¹. Species are zero-based
        indices into the columns of the (energy, species) electron factors.
        Returned host power axes are sign, ray, and energy. A requested
        amplitude audit retains a leading member axis. Signs use the same
        spectra, with separate phases, before populations are mixed.
        """
        from .backends import resolve_backend
        from .qualified_recipes import read_workflow_recipe

        inputs = _species_inputs(positions_A, species, q_lab_Ainv, factors)
        positions, groups, q, spectra = inputs
        medium = resolve_backend(backend, device)
        if len(positions) != len(self.weights) or type(workspace_bytes) is not int or workspace_bytes < 128:
            raise ValueError("supply the ensemble member count and at least 128 workspace bytes")
        if recipe_registry is not None and recipe != "auto":
            raise ValueError("recipe_registry requires recipe='auto'")
        if recipe == "auto":
            scope = _species_scope(medium, self.weights, inputs, workspace_bytes, return_amplitudes) if recipe_registry else None
            recipe = read_workflow_recipe(recipe_registry, scope, allowed={"species_broadcast"}, default="species_scalar")
            if recipe == "species_broadcast":
                largest = max(len(xyz) for xyz in positions)
                if largest*(16*spectra.shape[1]+64) + 48*len(spectra) > workspace_bytes:
                    recipe = "species_scalar"
        if recipe not in ("species_scalar", "species_broadcast"):
            raise ValueError("unknown signed species recipe")
        with medium.context():
            xp = medium.xp
            tensor = xp.asarray(spectra.T)
            power = xp.zeros((2, len(q), len(spectra)), dtype=xp.float64)
            traces = []
            species_count = spectra.shape[1]
            for xyz, labels, weight in zip(positions, groups, self.weights, strict=True):
                if weight == 0 and not return_amplitudes:
                    continue
                native = xp.asarray(xyz)
                blocked = recipe == "species_broadcast"
                matrix_bytes = 16*len(native)*species_count if blocked else 0
                bound = 64*len(native) + 48*len(spectra)
                if matrix_bytes + bound > workspace_bytes:
                    raise MemoryError("signed species phase cannot fit one ray in this workspace")
                block = max(1, (workspace_bytes-matrix_bytes)//bound)
                if blocked:
                    mask = xp.asarray(labels[:, None] == np.arange(species_count), dtype=xp.complex128)
                else:
                    columns = [xp.asarray(np.flatnonzero(labels == index)) for index in range(species_count)]
                trace = []
                for start in range(0, len(q), block):
                    rows = xp.asarray(q[start:start+block])
                    phase = xp.exp(-1j * (rows @ native.T))
                    if blocked:
                        basis = phase @ mask
                    else:
                        basis = xp.stack([phase[:, selected].sum(axis=1) for selected in columns], axis=1)
                    amplitude = xp.stack((basis @ tensor, basis.conj() @ tensor))
                    power[:, start:start+len(rows)] += weight*abs(amplitude)**2
                    if return_amplitudes:
                        trace.append(medium.to_host(amplitude))
                if return_amplitudes:
                    traces.append(np.concatenate(trace, axis=1))
            return medium.to_host(power), (np.asarray(traces) if return_amplitudes else None), recipe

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
