"""Exact uniform and short Fourier-density axial pair integrals for small motifs."""

from math import factorial

import numpy as np


def _bessel_orders(xp, x, maximum):
    if xp is np:
        from scipy.special import jv
        return [jv(order, x) for order in range(maximum+1)]
    from cupyx.scipy.special import j0, j1

    output = [j0(x), j1(x)]
    high = x >= 9.
    safe = xp.where(high, x, 1.)
    small = xp.where(high, 0., x)/2
    for order in range(2, maximum+1):
        regular = (2*(order-1)/safe)*output[-1]-output[-2]
        term = small**order/factorial(order)
        summed = term.copy()
        for offset in range(1, 34):
            term *= -(small*small)/(offset*(order+offset))
            summed += term
        output.append(xp.where(high, regular, summed))
    return output


def axial_pair_power(backend, xy_A, q_xy_Ainv, coefficients, *, density=None, block=16):
    """Integrate a finite motif with centered analyzed amplitudes through spin order two.

    Coefficients use (site, order -2 to +2, ray, analyzer, state, incoherent component).
    Supply normalized density Fourier coefficients for orders -2 to +2, or omit
    them for a uniform solid-angle azimuth. The supplied amplitudes must already
    include the coherent sum of paths, site contrast and polarization factors.
    """
    xp = backend.xp
    xy = xp.asarray(xy_A)
    q = xp.asarray(q_xy_Ainv)
    coefficients = xp.asarray(coefficients)
    if (xy.ndim != 2 or xy.shape[1] != 2 or q.ndim != 2 or q.shape[1] != 2
            or coefficients.ndim != 6 or coefficients.shape[:3] != (len(xy), 5, len(q))
            or type(block) is not int or block < 1):
        raise ValueError("use axial Cartesian coordinates, five amplitudes per site and a positive pair block")
    if density is None:
        density = {0: 1.}
    if (not isinstance(density, dict) or density.get(0) != 1.
            or any(type(order) is not int or abs(order) > 2 or not np.isfinite(value)
                   or density.get(-order) != np.conjugate(value) for order, value in density.items())):
        raise ValueError("a normalized Hermitian density needs orders between -2 and 2")
    result = xp.zeros(coefficients.shape[2:-1], dtype=xp.complex128)
    q_angle = xp.arctan2(q[:, 1], q[:, 0])
    q_length = xp.linalg.norm(q, axis=-1)
    delta = np.arange(5)[:, None]-np.arange(5)[None, :]
    maximum = 4+max(abs(order) for order in density)
    for i in range(0, len(xy), block):
        left = slice(i, i+block)
        for k in range(0, len(xy), block):
            right = slice(k, k+block)
            displacement = xy[left, None]-xy[None, right]
            x = xp.linalg.norm(displacement, axis=-1)[..., None]*q_length
            psi = q_angle-xp.arctan2(displacement[..., 1], displacement[..., 0])[..., None]
            orders = _bessel_orders(xp, x, maximum)
            kernels = []
            for order in range(-4, 5):
                kernel = 0.
                for offset, weight in density.items():
                    m = order+offset
                    sign = -1 if m < 0 and m % 2 else 1
                    kernel = kernel+weight*sign*(-1j)**m*orders[abs(m)]*xp.exp(1j*m*psi)
                kernels.append(kernel)
            kernel = xp.stack(kernels)[xp.asarray(delta+4)]
            result += xp.einsum("ijabr,aircsp,bjrcsp->rcs", kernel, coefficients[left],
                                coefficients[right].conj(), optimize=True)
    scale = float(abs(result.real).max()) if result.size else 0.
    imaginary = float(abs(result.imag).max())/(scale or 1.) if result.size else 0.
    if imaginary > 1e-11 or (result.size and float(result.real.min()) < -1e-11*scale):
        raise ArithmeticError("axial pair integration lost Hermiticity or nonnegative power")
    return xp.maximum(result.real, 0.), imaginary
