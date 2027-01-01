"""Batched forward predictions and diagnostics for nonunique observations."""

from operator import index

import numpy as np

from .conventions import real_array


def forward_sweep(parameters, predict, *, chunk_size=32):
    """Yield parameter slices and predictions in input order.

    ``parameters`` maps names to equally long one-dimensional parameter
    arrays. ``predict`` receives each sliced mapping and returns predictions
    with a leading row axis. The model can define units and accept ordered
    categorical parameters alongside numerical ones.
    """
    if not parameters or not callable(predict) or isinstance(chunk_size, bool) or index(chunk_size) < 1:
        raise ValueError("provide parameter columns, a callable predictor and a positive chunk size")
    columns = {name: np.asarray(values) for name, values in parameters.items()}
    count = columns[next(iter(columns))].size
    if not count or any(values.shape != (count,) for values in columns.values()):
        raise ValueError("all parameter columns must be one-dimensional with the same positive length")
    shape = None
    for start in range(0, count, chunk_size):
        stop = min(start + chunk_size, count)
        selection = slice(start, stop)
        result = np.asarray(predict({name: values[selection] for name, values in columns.items()}))
        if not result.ndim or len(result) != stop - start or result.dtype.kind not in "fiu":
            raise ValueError("predict must give a real array with a leading parameter row axis")
        if shape is not None and result.shape[1:] != shape:
            raise ValueError("prediction observation shape changed between chunks")
        shape = result.shape[1:]
        yield selection, result


def weighted_residuals(predicted, observed, uncertainty, *, valid=None):
    """Compute ``(predicted - observed) / uncertainty`` on declared support.

    Observations, uncertainties and an optional Boolean validity mask
    broadcast with the prediction. Residuals outside the mask are NaN.
    """
    candidates = np.broadcast_arrays(np.asarray(predicted), np.asarray(observed), np.asarray(uncertainty))
    if any(values.dtype.kind not in "fiu" for values in candidates):
        raise ValueError("predictions, observations and uncertainties must be real")
    shape = candidates[0].shape
    mask = np.ones(shape, dtype=bool) if valid is None else np.broadcast_to(np.asarray(valid), shape)
    if mask.dtype.kind != "b":
        raise ValueError("valid must be Boolean")
    predictions, measurements, sigma = (np.asarray(values[mask], dtype=float) for values in candidates)
    if not all(np.all(np.isfinite(values)) for values in (predictions, measurements, sigma)) or np.any(sigma <= 0):
        raise ValueError("valid predictions and observations must be finite with positive uncertainty")
    residuals = np.full(shape, np.nan)
    residuals[mask] = (predictions - measurements) / sigma
    return residuals


def sensitivity_rank(jacobian, *, relative_tolerance=1e-8):
    """Return singular values and the rank of a scaled observation-by-parameter matrix."""
    matrix = real_array(jacobian, "sensitivity matrix")
    if matrix.ndim != 2 or not all(matrix.shape) or not 0 < relative_tolerance < 1:
        raise ValueError("provide a nonempty two-dimensional matrix and a relative tolerance in (0, 1)")
    singular = np.linalg.svd(matrix, compute_uv=False)
    return singular, int(np.count_nonzero(singular > relative_tolerance * singular[0]))


def disjoint_mixtures(state_intensities, *, reference=0, tolerance=1e-10):
    """Find disjoint reference-intensity mixtures with the same normalized spectrum.

    The input axes are state and energy. Returned weights sum to one per
    mixture and apply to each state's spectrum divided by its intensity at
    the reference energy. Divide by the raw reference intensity and then
    renormalize to obtain comparable number-population weights.
    """
    curves = real_array(state_intensities, "state intensities")
    if curves.ndim != 2 or curves.shape[0] < 2 or not 0 <= reference < curves.shape[1] or not 0 < tolerance < 1:
        raise ValueError("provide at least two spectra, a reference index and a tolerance in (0, 1)")
    anchor = curves[:, reference]
    if np.any(curves < 0) or np.any(anchor <= 0):
        raise ValueError("state intensities must be nonnegative and positive at the reference")
    normalized = curves / anchor[:, None]
    _, _, vectors = np.linalg.svd(normalized.T, full_matrices=True)
    direction = vectors[-1]
    sign = np.argmax(abs(direction))
    direction *= np.sign(direction[sign])
    positive, negative = np.maximum(direction, 0), np.maximum(-direction, 0)
    if min(positive.sum(), negative.sum()) == 0:
        raise ValueError("the spectra have no supported null mixture")
    mixtures = np.stack([positive / positive.sum(), negative / negative.sum()])
    prediction = mixtures @ normalized
    if np.max(abs(prediction[0] - prediction[1])) > tolerance:
        raise ValueError("the spectra have no disjoint mixture at the requested tolerance")
    return mixtures, prediction
