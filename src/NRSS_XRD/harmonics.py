"""Discrete path-pair intensity reduction on the active complex128 backend."""

from dataclasses import dataclass

import numpy as np
from scipy.fft import next_fast_len

from .backends import resolve_backend


@dataclass(frozen=True, slots=True)
class PathPower:
    """Native power and the measured imaginary residual divided by peak power."""

    power: object
    imaginary_peak: float


def _grid(spins):
    return 2*np.pi*np.arange(spins)/spins


def _uniform_offset(angles):
    offsets = angles - _grid(len(angles))
    return offsets[0] if np.allclose(offsets, offsets[0], rtol=0, atol=1e-12) else None


def _synthesize(xp, coefficients, modes, angles):
    delta = _uniform_offset(angles)
    if delta is not None and len(angles) >= len(modes):
        dense = xp.zeros((coefficients.shape[0], len(angles), *coefficients.shape[2:]), dtype=xp.complex128)
        dense[:, modes % len(angles)] = coefficients * xp.exp(1j*xp.asarray(modes)*delta)[None, :, None, None]
        return xp.fft.ifft(dense, axis=1)*len(angles)
    exponential = xp.exp(1j*xp.asarray(angles[:, None]*modes))
    return xp.einsum("nm,rmsp->rnsp", exponential, coefficients, optimize=True)


def _normalize_weights(xp, weights, rays, nodes):
    raw = xp.ones(nodes, dtype=xp.float64) if weights is None else xp.asarray(weights)
    if raw.dtype.kind not in "fiu" or raw.shape not in ((nodes,), (rays, nodes)):
        raise ValueError("weights must be real per azimuth or per ray and azimuth")
    if not bool(xp.all(xp.isfinite(raw) & (raw >= 0))):
        raise ValueError("weights must be finite and nonnegative")
    peak = raw.max(axis=-1, keepdims=True)
    if not bool(xp.all(peak > 0)):
        raise ValueError("every weight row needs positive finite mass")
    scaled = raw.astype(xp.float64, copy=False) / peak
    return scaled.reshape(-1, nodes) / scaled.sum(axis=-1, keepdims=True).reshape(-1, 1)


def path_pair_intensity(optical, lattice, azimuth_rad, *, weights=None, optical_start_rad=0.,
                        method="harmonic", pair_block=8, workspace_bytes=256*2**20,
                        backend="numpy", device=None):
    """Reduce coherent path powers on an explicitly supplied quadrature.

    Optical samples and lattice values use (ray, azimuth, stream, path).
    Optical samples are on a complete odd equispaced circle (radians).
    Lattice values use the requested arbitrary azimuths. Streams represent
    independent outputs or input eigenfields with any amplitude weights
    already included. The result is native (ray, stream), in electron²
    if optical amplitudes are in reduced electrons.

    Harmonic reduction is an identity for the periodic interpolant on the
    supplied lattice grid. It provides no physical interpolation guarantee.
    """
    if method not in ("explicit","harmonic"):
        raise ValueError("method must be explicit or harmonic")
    if type(pair_block) is not int or pair_block < 1 or type(workspace_bytes) is not int or workspace_bytes < 1:
        raise ValueError("positive integer pair block and workspace required")
    angles = np.asarray(azimuth_rad)
    if (angles.ndim != 1 or not angles.size or angles.dtype.kind not in "fiu"
            or not np.isfinite(angles).all() or not np.isfinite(optical_start_rad)):
        raise ValueError("provide a finite azimuth vector and optical origin in radians")
    angles = angles - optical_start_rad
    backend = resolve_backend(backend, device)
    xp = backend.xp
    with backend.context():
        optical, lattice = xp.asarray(optical), xp.asarray(lattice)
        if (optical.ndim != 4 or lattice.ndim != 4 or optical.shape[1] % 2 == 0
                or optical.shape[1] < 1 or optical.shape[0] != lattice.shape[0]
                or not all(optical.shape) or optical.shape[2:] != lattice.shape[2:]
                or lattice.shape[1] != len(angles)):
            raise ValueError("matching ray, stream and path axes with odd optical sampling are required")
        if optical.dtype.kind not in "fiuc" or lattice.dtype.kind not in "fiuc":
            raise ValueError("path amplitudes must be real or complex numbers")
        if not bool(xp.isfinite(optical).all() & xp.isfinite(lattice).all()):
            raise ValueError("path amplitudes must be finite")
        nr, order, streams, paths = optical.shape
        w = _normalize_weights(xp, weights, nr, len(angles))
        mode = np.arange(-(order//2), order//2+1)
        coefficients = xp.fft.fftshift(xp.fft.fft(optical.astype(xp.complex128, copy=False), axis=1), axes=1)/order
        lattice = lattice.astype(xp.complex128, copy=False)
        if method == "explicit":
            values = _synthesize(xp, coefficients, mode, angles)
            power = xp.sum(w[..., None] * abs(xp.sum(values*lattice, axis=-1))**2, axis=1)
            return PathPower(power, 0.)

        diff = np.arange(1-order, order)
        nf = next_fast_len(len(diff))
        work_pair = 16*nr*streams*(4*len(angles)+4*nf+4*len(diff))
        available = workspace_bytes - 16*nr*len(mode)*streams*paths - 16*nr*nf*streams*paths
        pair_block = min(pair_block, available//work_pair)
        if pair_block < 1:
            raise MemoryError("harmonic path pairs exceed the workspace")
        values = _synthesize(xp, coefficients, mode, _grid(nf))
        total = xp.zeros((nr, streams), dtype=xp.complex128)
        delta = _uniform_offset(angles)
        uniform = delta is not None and len(angles) >= len(diff)
        if uniform:
            shift = xp.exp(1j*xp.asarray(diff)*delta)
        else:
            conversion = xp.exp(1j*xp.asarray(angles[:, None]*diff))
        for start in range(0, paths*paths, pair_block):
            left, right = np.divmod(np.arange(start, min(paths*paths,start+pair_block)), paths)
            optical_products = values[...,left] * values[...,right].conj()
            d = xp.fft.fft(optical_products, axis=1)[:,diff % nf] / nf
            lattice_products = lattice[...,left] * lattice[...,right].conj() * w[...,None,None]
            if uniform:
                moments = xp.fft.ifft(lattice_products, axis=1)[:,diff % len(angles)]
                moments *= (len(angles)*shift)[None,:,None,None]
            else:
                moments = xp.einsum("nd,rnsp->rdsp",conversion,lattice_products,optimize=True)
            total += xp.sum(d * moments, axis=(1,3))
        peak = max(float(xp.max(xp.abs(total.real))), np.finfo(float).tiny)
        imaginary = float(xp.max(xp.abs(total.imag)))/peak
        if not np.isfinite(peak) or not np.isfinite(imaginary) or imaginary > 1e-11:
            raise ArithmeticError("path pair contraction left a nonphysical imaginary residual")
        if float(xp.min(total.real)) < -1e-11*peak:
            raise ArithmeticError("path pair contraction gave negative power")
        return PathPower(total.real, imaginary)
