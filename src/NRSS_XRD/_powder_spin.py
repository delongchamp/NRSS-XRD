"""Projected Born cell and lattice harmonics for continuous specimen spin."""

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy.fft import next_fast_len

from ._powder_bessel import spatial_modes


class PowderConvergenceError(RuntimeError):
    """The continuous projected powers did not meet the requested tolerance."""


def spin_basis(axis):
    """Return a right-handed basis with the specimen spin axis as its third column."""
    ref = np.eye(3)[np.argmin(abs(axis))]
    x = ref - axis * (ref @ axis)
    x /= np.linalg.norm(x)
    return np.column_stack((x, np.cross(axis, x), axis))


def spin_rotations(angles):
    """Active rotations about the last coordinate of the local spin frame."""
    cosine, sine = np.cos(angles), np.sin(angles)
    zeros, ones = np.zeros_like(cosine), np.ones_like(cosine)
    return np.stack((cosine, -sine, zeros, sine, cosine, zeros, zeros, zeros, ones), axis=-1).reshape(-1, 3, 3)


def incident_components(beam, angles):
    """Pure Jones vectors or an incoherent decomposition of each density matrix."""
    fields = beam.fields(angles)
    if fields is not None:
        return fields[:, None, :]
    coherence = beam.coherencies
    values, vectors = np.linalg.eigh(coherence)
    return vectors.swapaxes(-1, -2) * np.sqrt(np.maximum(values, 0))[..., None]


def cutoff(argument, tail):
    """Bound two-sided phase tail by a contour estimate and its geometric majorant."""
    if argument == 0:
        return 0

    def enough(order):
        n = order + 1
        if n <= argument:
            return False
        ratio = n / argument
        alpha = math.acosh(ratio) if math.isfinite(ratio) else math.log(2 * n) - math.log(argument)
        exponent = math.sqrt((n - argument) * (n + argument)) - n * alpha
        return math.log(2) + exponent - math.log(-math.expm1(-alpha)) <= math.log(tail)

    low = int(argument)
    high = low + 8
    while not enough(high):
        high = low + (high - low) * 2
    while high - low > 1:
        middle = (high + low) // 2
        if enough(middle):
            high = middle
        else:
            low = middle
    return high


@dataclass(frozen=True, slots=True)
class Support:
    """Angular support for the motif, the repeat axes and complete power."""

    motif: int
    lattice: tuple
    motif_power: int
    lattice_power: int
    joint_power: int

    @classmethod
    def estimate(cls, rho, radius, axes, tail):
        extent = rho * radius
        lattice_extent = rho * axes
        lattice_sum = float(lattice_extent.sum())
        return cls(cutoff(extent, tail), tuple(cutoff(x, tail) for x in lattice_extent),
                   cutoff(2 * extent, tail) + 4, cutoff(2 * lattice_sum, tail),
                   cutoff(2 * (extent + lattice_sum), tail) + 4)

    def widths(self, method, step=0):
        if method == "direct":
            n = next_fast_len(max(12, self.joint_power + 1), real=True)
            refined = next_fast_len(n + max(n // 7, 7), real=True)
            return n if step == 0 else refined * 2**(step - 1)
        if method == "split_fft":
            p, w = self.motif_power, self.lattice_power
            n_p = next_fast_len(2 * p + 1, real=True)
            width = min(p, w)
            n_w = 1 if w == 0 else next_fast_len(max(2 * width, w + width) + 1, real=True)
            if step:
                n_p = next_fast_len(n_p + max(7, n_p // 7), real=True) * 2**(step - 1)
                n_w = (next_fast_len(n_w + max(7, n_w // 7), real=True) * 2**(step - 1)
                       if w else n_w)
            return n_p, n_w, width
        growth = 0 if not step else 4 * 2**(step - 1)
        motif = self.motif + growth if self.motif else 0
        lattice = tuple(x + growth if x else 0 for x in self.lattice)
        # Optical orders ±2 multiply the cell amplitude. The trapezoidal
        # mean is exact for the finite series product power at this width.
        n = next_fast_len(2 * (motif + sum(lattice) + 2) + 1)
        return n, motif, lattice


@lru_cache(maxsize=1)
def _grouped_phase_kernel():
    import cupy as cp

    return cp.RawKernel(r"""
#include <cupy/complex.cuh>
extern "C" __global__ void spin_phase(
    const double *q, const double *points, const double *cov, const double *weights,
    const int *boundaries, const double *angles, const long long output_size,
    const int width, const int groups, const int anisotropic, complex<double>* out
) {
    const long long index = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= output_size) return;
    int g = index % groups;
    const long long row = index / groups;
    double c, s;
    sincos(angles[row % width], &s, &c);
    const double* qr = q + 3 * (row / width);
    const double x = qr[0] * c + qr[1] * s;
    const double y = qr[1] * c - qr[0] * s;
    const double z = qr[2];
    double re = 0., im = 0.;
    for (int k = boundaries[g]; k < boundaries[g+1]; ++k) {
        const double* r = points + 3 * k;
        double a, b;
        sincos(-(x * r[0] + y * r[1] + z * r[2]), &b, &a);
        double weight = weights[k];
        if (anisotropic) {
            const double* t = cov + 6 * k;
            weight *= exp(-0.5 * (t[0]*x*x + t[1]*y*y + t[2]*z*z +
                                  t[3]*x*y + t[4]*x*z + t[5]*y*z));
        }
        re += weight * a;
        im += weight * b;
    }
    out[index] = complex<double>(re, im);
}
""", "spin_phase")


def rotate_q(xp, q, phi):
    cosine, sine = xp.cos(phi), xp.sin(phi)
    x, y, z = (q[:, i, None] for i in range(3))
    return xp.stack((x * cosine + y * sine, y * cosine - x * sine,
                     xp.broadcast_to(z, (len(q), len(phi)))), axis=-1)


def _density_covariance(covariance):
    return np.column_stack([covariance[:, 0, 0], covariance[:, 1, 1], covariance[:, 2, 2],
                            2 * covariance[:, 0, 1], 2 * covariance[:, 0, 2], 2 * covariance[:, 1, 2]])


class Motif:
    """One pose on the numerical backend with optical response classes and spatial support."""

    def __init__(self, xp, positions, occupancy, displacement, labels, base, vectors, counts, anisotropic):
        self.xp = xp
        self.sort = np.argsort(labels, kind="stable")
        self.index = np.r_[0, np.cumsum(np.bincount(labels))].astype(np.int32)
        self.group_count = len(self.index) - 1
        points = (positions - positions.mean(axis=0)) @ base.T
        axes = vectors @ base.T
        self.points = xp.asarray(np.ascontiguousarray(points[self.sort]))
        self.axes = xp.asarray(np.ascontiguousarray(axes))
        self.occupancy = xp.asarray(np.ascontiguousarray(occupancy[self.sort]))
        self.counts = counts
        self.radius = float(np.hypot(points[:, 0], points[:, 1]).max(initial=0.))
        self.axes_radius = np.hypot(axes[:, 0], axes[:, 1]) * (counts - 1) / 2
        self.anisotropic = anisotropic
        self.sample_kernel = "numpy" if xp is np else "cuda-fused-phase"
        cov = _density_covariance(base @ displacement @ base.T)[self.sort] if anisotropic else np.empty((0, 6))
        self.covariance = xp.asarray(np.ascontiguousarray(cov))
        self.boundaries = xp.asarray(self.index)

    def grouped(self, site_values):
        xp = self.xp
        if self.group_count == len(self.sort):
            return site_values
        if self.group_count == 1:
            return site_values.sum(axis=-1, keepdims=True)
        return xp.stack([site_values[..., lo:hi].sum(axis=-1) for lo, hi in zip(self.index[:-1], self.index[1:])], axis=-1)

    def sampled(self, q, phi):
        xp = self.xp
        shape = (len(q), len(phi), self.group_count)
        if xp is not np:
            from cupy.cuda import nvrtc
            from cupy.cuda.compiler import CompileException

            output = xp.empty(shape, dtype=xp.complex128)
            if self.sample_kernel == "cuda-fused-phase":
                size = output.size
                try:
                    _grouped_phase_kernel()(((size + 127) // 128,), (128,),
                                            (q, self.points, self.covariance, self.occupancy, self.boundaries,
                                             phi, np.int64(size), np.int32(len(phi)), np.int32(self.group_count),
                                             np.int32(self.anisotropic), output))
                    return output
                except (CompileException, nvrtc.NVRTCError, ImportError):
                    self.sample_kernel = "cupy-streamed-phase"
            rotated = rotate_q(xp, q, phi)
            monomial = None
            if self.anisotropic:
                x, y, z = xp.moveaxis(rotated, -1, 0)
                monomial = xp.stack((x*x, y*y, z*z, x*y, x*z, y*z), axis=-1)
            output.fill(0)
            for g, (lo, hi) in enumerate(zip(self.index[:-1], self.index[1:], strict=True)):
                for k in range(lo, hi):
                    exponent = -1j * (rotated @ self.points[k])
                    if monomial is not None:
                        exponent -= 0.5 * (monomial @ self.covariance[k])
                    output[..., g] += self.occupancy[k] * xp.exp(exponent)
            return output
        rotated = rotate_q(xp, q, phi)
        phase = rotated @ self.points.T
        exponent = -1j * phase
        if self.anisotropic:
            x, y, z = np.moveaxis(rotated, -1, 0)
            monomial = np.stack((x*x, y*y, z*z, x*y, x*z, y*z), axis=-1)
            exponent -= 0.5 * (monomial @ self.covariance.T)
        np.exp(exponent, out=exponent)
        exponent *= self.occupancy
        return self.grouped(exponent)

    def modes(self, q, width):
        return self.grouped(spatial_modes(self.xp, q, self.points, width, self.occupancy))

    def lattice_power(self, q, phi):
        xp = self.xp
        wave = rotate_q(xp, q, phi) @ self.axes.T / (2 * xp.pi)
        wave -= xp.rint(wave)
        power = xp.ones(wave.shape[:-1], dtype=xp.float64)
        for i, count in enumerate(self.counts):
            if count > 1:
                ratio = count * xp.sinc(count * wave[..., i]) / xp.sinc(wave[..., i])
                power *= ratio * ratio
        return power


def optical_classes(factors, frames, f0, displacement):
    """Group identical full frame responses, finite-q coefficients and isotropic damping."""
    n = factors.shape[1]
    isotropic = displacement[:, 0, 0]
    anisotropic = not np.array_equal(displacement, isotropic[:, None, None] * np.eye(3))
    arrays = [np.ascontiguousarray(np.moveaxis(values, 1, 0)).view(np.uint8).reshape(n, -1)
              for values in [factors, *frames.values()]]
    if f0 is not None:
        arrays.extend(np.ascontiguousarray(x).view(np.uint8).reshape(n, -1) for x in f0)
    if not anisotropic:
        arrays.append(np.ascontiguousarray(isotropic).view(np.uint8).reshape(n, -1))
    _, representatives, labels = np.unique(np.concatenate(arrays, axis=1), axis=0,
                                            return_index=True, return_inverse=True)
    return representatives, labels.ravel(), anisotropic


_OPTICAL_ANGLES = 2 * np.pi * np.arange(5) / 5
_OPTICAL_ROTATION = spin_rotations(_OPTICAL_ANGLES)
_OPTICAL_DFT = np.exp(-1j * np.arange(-2, 3)[:, None] * _OPTICAL_ANGLES) / 5


def optical_coefficients(xp, tensors, fixed, base, incoming, outgoing, q, f0, isotropic):
    """Project exact E1 amplitude orders ±2, keeping the full field components."""
    fixed = xp.asarray(fixed)
    tensor = base @ tensors @ base.T
    rotations = xp.asarray(_OPTICAL_ROTATION)
    samples = rotations[:, None] @ tensor @ rotations[:, None].transpose(0, 1, 3, 2)
    samples += fixed
    modes = xp.asarray(_OPTICAL_DFT) @ samples.reshape(5, -1)
    modes = modes.reshape(5, len(tensors), 3, 3)
    response = xp.einsum("rai,kgij,bj->rgkab", outgoing, modes, incoming)
    q2 = xp.sum(q * q, axis=-1)
    if f0 is not None:
        coefficients, offsets = f0
        correction = xp.exp(-q2[:, None, None] * coefficients[None, :, 4:8] / (4 * xp.pi)**2)
        correction = xp.sum(correction * coefficients[None, :, :4], axis=-1) + offsets
        response[:, :, 2] += correction[..., None, None] * (outgoing @ incoming.T)[:, None]
    if isotropic is not None:
        response *= xp.exp(-0.5 * q2[:, None] * isotropic)[..., None, None, None]
    return xp.ascontiguousarray(response.reshape(len(q), len(tensors), 5, -1))


def _sampled_amplitude(motif, q, phi, response):
    xp = motif.xp
    grouped = motif.sampled(q, phi)
    modes = grouped @ response.reshape(len(q), motif.group_count, -1)
    modes = modes.reshape(len(q), len(phi), 5, response.shape[-1])
    weights = xp.exp(1j * phi[:, None] * xp.arange(-2, 3))
    return xp.einsum("rtkc,tk->rtc", modes, weights)


def _angles(xp, n, offset):
    return (xp.arange(n, dtype=xp.float64) + offset) * (2 * xp.pi / n)


def direct_power(motif, q, response, n, offset):
    """Compute a periodic mean at a common set of motif and lattice nodes."""
    xp = motif.xp
    phi = _angles(xp, n, offset)
    amplitude = _sampled_amplitude(motif, q, phi, response)
    return xp.mean(xp.abs(amplitude)**2 * motif.lattice_power(q, phi)[..., None], axis=1)


def series_power(motif, q, response, widths, fft):
    """Apply Parseval by evaluating four independently truncated amplitude series."""
    xp = motif.xp
    n, width, lattice_width = widths
    spectrum = xp.zeros((len(q), response.shape[-1], n), dtype=xp.complex128)
    grouped = motif.modes(q, width)
    orders = xp.arange(-width, width + 1)
    for i, shift in enumerate(range(-2, 3)):
        spectrum[..., (orders + shift) % n] += (grouped @ response[:, :, i]).transpose(0, 2, 1)
    weights = xp.ones((len(q), n), dtype=xp.float64)
    for i, count in enumerate(motif.counts):
        if count == 1:
            continue
        half = lattice_width[i]
        sites = (xp.arange(count, dtype=xp.float64) - (count - 1) / 2)[:, None] * motif.axes[i]
        axis_modes = spatial_modes(xp, q, sites, half, 1.).sum(axis=-1)
        padded = xp.zeros((len(q), n), dtype=xp.complex128)
        padded[:, xp.arange(-half, half + 1) % n] = axis_modes
        weights *= xp.abs(fft(padded, "ifft"))**2 * n**2
    return xp.mean(xp.abs(fft(spectrum, "ifft"))**2 * weights[:, None, :], axis=-1) * n**2


def cell_spectrum(motif, q, response, n, offset, fft):
    """Build the complex Fourier coefficients of the real projected cell power."""
    xp = motif.xp
    amplitude = _sampled_amplitude(motif, q, _angles(xp, n, offset), response)
    power = xp.ascontiguousarray((xp.abs(amplitude)**2).transpose(0, 2, 1))
    modes = fft(power, "rfft") / n
    if offset:
        modes *= xp.exp(-2j*xp.pi * offset / n * xp.arange(modes.shape[-1]))
    return modes


def lattice_spectrum(motif, q, n, offset, fft):
    """Build real-power Fourier coefficients of the finite lattice on its own grid."""
    xp = motif.xp
    modes = fft(motif.lattice_power(q, _angles(xp, n, offset)), "rfft") / n
    if offset:
        modes *= xp.exp(-2j*xp.pi * offset / n * xp.arange(modes.shape[-1]))
    return modes


def spectral_power(xp, cell, lattice, width):
    """Contract matching orders with one DC term and two conjugate half-spectra."""
    result = cell[..., 0].real * lattice[:, None, 0].real
    overlap = cell[..., 1:width + 1] * lattice[:, None, 1:width + 1].conj()
    return result + 2 * xp.sum(overlap.real, axis=-1)
