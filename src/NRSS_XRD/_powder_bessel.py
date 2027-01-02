"""Bessel coefficients for analytical uniform specimen spin."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def _device_ladder():
    import cupy as cp

    return cp.RawKernel(r"""
extern "C" __global__ void bessel_ladder(
    const double* arguments, const long long size, const int top, const int stop,
    double* modes, int* scales
) {
    const long long j = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (j >= size) return;
    const double x = arguments[j];
    if (x < 0x1p-128) {
        for (int m = 0; m <= stop; ++m) modes[m * size + j] = m == 0 ? 1. : 0.;
        return;
    }
    double above = 0., here = 1., sum = 0.;
    int shift = 0;
    for (int m = top; m >= 0; --m) {
        if (fabs(here) > 0x1p384) {
            above *= 0x1p-512;
            here *= 0x1p-512;
            sum *= 0x1p-512;
            shift += 512;
        }
        if ((m & 1) == 0) sum += (m == 0 ? here : 2. * here);
        if (m <= stop) {
            modes[m * size + j] = here;
            scales[m * size + j] = shift;
        }
        double below = (2. * m / x) * here - above;
        above = here;
        here = below;
    }
    for (int m = 0; m <= stop; ++m) {
        const long long index = m * size + j;
        modes[index] = ldexp(modes[index] / sum, scales[index] - shift);
    }
}
""", "bessel_ladder")


def bessel_ladder(xp, arguments, order):
    """Return nonnegative orders with scaled Miller recurrence and even-mode normalization."""
    x = xp.ascontiguousarray(arguments).ravel()
    # The margin beyond the retained orders suppresses the unwanted growing
    # solution in Miller's recurrence. The retained cutoff is chosen separately.
    top = order + max(32, int(6 * (order + 1)**(1 / 3)))
    shape = (order + 1, x.size)
    modes = xp.empty(shape, dtype=xp.float64)
    scales = xp.empty(shape, dtype=xp.int32)
    if xp is not np:
        _device_ladder()(((x.size + 127) // 128,), (128,),
                         (x, np.int64(x.size), np.int32(top), np.int32(order), modes, scales))
    else:
        tiny = x < 2.**-128
        twice_inverse = 2. / np.maximum(x, 2.**-128)
        here = np.ones(x.shape)
        above = np.zeros(x.shape)
        total = np.zeros(x.shape)
        shift = np.zeros(x.shape, dtype=np.int32)
        for m in range(top, -1, -1):
            large = abs(here) > 2.**384
            if np.any(large):
                here[large] *= 2.**-512
                above[large] *= 2.**-512
                total[large] *= 2.**-512
                shift[large] += 512
            if m % 2 == 0:
                total += (1 if m == 0 else 2) * here
            if m <= order:
                modes[m] = here
                scales[m] = shift
            above, here = here, m * twice_inverse * here - above
        modes /= total
        scales -= shift
        np.ldexp(modes, scales, out=modes)
        if tiny.any():
            modes[:, tiny] = 0
            modes[0, tiny] = 1
    return modes.reshape((order + 1, *arguments.shape))


def spatial_modes(xp, q, positions, order, occupancy):
    """Signed orders from -order through +order for each separately phased site."""
    radius = xp.hypot(positions[:, 0], positions[:, 1])
    rho = xp.hypot(q[:, 0], q[:, 1])
    delta = xp.arctan2(positions[:, 1], positions[:, 0])[None, :]
    delta = delta - xp.arctan2(q[:, 1], q[:, 0])[:, None]
    ladder = bessel_ladder(xp, rho[:, None] * radius, order)
    phase_z = occupancy * xp.exp(-1j * q[:, 2, None] * positions[:, 2])
    angle = xp.arange(1, order + 1, dtype=xp.float64)[:, None, None]
    modes = xp.empty((2 * order + 1, len(q), len(positions)), dtype=xp.complex128)
    for side in ((-1, 1) if order else ()):
        values = ladder[1:] * xp.exp(1j * angle * (side * delta - xp.pi / 2))
        indices = slice(order + 1, None) if side > 0 else slice(order - 1, None, -1)
        modes[indices] = values
    modes[order] = ladder[0]
    modes *= phase_z
    return modes.transpose(1, 0, 2)
