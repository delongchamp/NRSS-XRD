"""Bounded persistent lattice moments for a discrete angular interpolant."""

from collections import OrderedDict
from threading import RLock

import numpy as np
from scipy.fft import next_fast_len

from .harmonics import PathPower, _grid, _synthesize, _uniform_offset


class LatticeMomentCache:
    """Own reusable native complex128 lattice moments in a bounded LRU.

    Pass one instance to prepare_azimuth and use the harmonic_cached recipe.
    Share it across response edits only while the physical lattice inputs
    match. The key includes the ordered ray tile and mask, layer modes,
    energy, domain, normalized angular weights, angle grid, interpolation
    order, precision, device and polarization projection. It excludes the
    contrast tensors used to form the optical amplitudes.

    resident_bytes counts arrays owned by the cache. CUDA's process allocator
    may retain freed blocks independently. Use release() or a context manager
    to remove all cached entries. Releasing a PreparedAzimuth releases its
    optical table. Its separately supplied cache retains its own lifetime.
    """

    def __init__(self, max_bytes=64 * 2**20):
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("max_bytes must be a positive integer")
        self._limit = max_bytes
        self._entries = OrderedDict()
        self._lock = RLock()
        self._bytes = self._hits = self._builds = self._evictions = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()

    def release(self):
        """Release all owned moments and retain cumulative counters."""
        with self._lock:
            self._entries.clear()
            self._bytes = 0

    def info(self):
        """Return the owned byte count, entry count and cumulative counters."""
        with self._lock:
            return dict(resident_bytes=self._bytes, max_bytes=self._limit, entries=len(self._entries),
                        hits=self._hits, builds=self._builds, evictions=self._evictions)

    def _get(self, key, size, build):
        with self._lock:
            if key in self._entries:
                self._hits += 1
                self._entries.move_to_end(key)
                return self._entries[key]
            if size > self._limit:
                raise MemoryError("one lattice moment tile exceeds the cache budget")
            while self._bytes + size > self._limit:
                _, old = self._entries.popitem(last=False)
                self._bytes -= old.nbytes
                self._evictions += 1
            value = build()
            if value.nbytes != size:
                raise ArithmeticError("unexpected lattice moment size")
            self._entries[key] = value
            self._bytes += size
            self._builds += 1
            return value


def _short_grid_size(order):
    return next_fast_len(2 * order - 1)


def _short_moments(xp, lattice, azimuth, normalized, order, workspace_bytes):
    """FFT of signed lattice moments, divided by the number of short nodes."""
    nr, nodes, streams, paths = lattice.shape
    short = _short_grid_size(order)
    diff = np.arange(1 - order, order)
    total_bytes = 16 * nr * short * streams * paths**2
    if lattice.dtype != xp.complex128:
        raise ValueError("lattice moments require complex128")
    offset = _uniform_offset(azimuth)
    uniform = offset is not None and nodes >= len(diff)
    conversion_bytes = 0 if uniform else 32 * nodes * len(diff)
    available = workspace_bytes - total_bytes - conversion_bytes - lattice.nbytes
    pair_bytes = 16 * nr * streams * (4 * nodes + 4 * short)
    pair_block = min(8, available // pair_bytes)
    if pair_block < 1:
        raise MemoryError("lattice moment build exceeds the workspace")
    h = xp.empty((nr, short, streams, paths**2), dtype=xp.complex128)
    if uniform:
        shift = xp.exp(1j * xp.asarray(diff) * offset) * nodes
    else:
        convert = xp.exp(1j * xp.asarray(azimuth[:, None] * diff))
    for start in range(0, paths**2, pair_block):
        stop = min(start + pair_block, paths**2)
        left, right = np.divmod(np.arange(start, stop), paths)
        products = lattice[..., left] * lattice[..., right].conj() * normalized[..., None, None]
        if uniform:
            moments = xp.fft.ifft(products, axis=1)[:, diff % nodes]
            moments *= shift[None, :, None, None]
        else:
            moments = xp.einsum("nd,rnsp->rdsp", convert, products, optimize=True)
        signed = xp.zeros((nr, short, streams, stop - start), dtype=xp.complex128)
        signed[:, diff % short] = moments
        h[..., start:stop] = xp.fft.fft(signed, axis=1) / short
    return h.reshape(nr, short, streams, paths, paths)


def _contract_short_grid(xp, optical, h):
    order = optical.shape[1]
    modes = np.arange(-(order // 2), order // 2 + 1)
    coefficients = xp.fft.fftshift(xp.fft.fft(optical, axis=1), axes=1) / order
    values = _synthesize(xp, coefficients, modes, _grid(h.shape[1]))
    # A single moment stream can serve all fully projected optical streams.
    total = xp.sum(xp.einsum("rksi,rksij,rksj->rks", values, h, values.conj()), axis=1)
    peak = max(float(xp.max(abs(total.real))), np.finfo(float).tiny)
    residue = float(xp.max(abs(total.imag))) / peak
    if not np.isfinite(peak) or not np.isfinite(residue) or residue > 1e-11 or float(total.real.min()) < -1e-11 * peak:
        raise ArithmeticError("cached path pairs produced nonphysical power")
    return PathPower(xp.maximum(0., total.real), residue)
