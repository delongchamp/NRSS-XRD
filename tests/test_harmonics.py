"""Verify signed mode sums against independently evaluated path traces."""

import numpy as np
import pytest

from NRSS_XRD import path_pair_intensity
from NRSS_XRD.backends import resolve_backend


def check_path_pairs(backend):
    rng = np.random.default_rng(4431)
    template = (3, 9, 2, 8)
    optical = rng.normal(size=template) + 1j*rng.normal(size=template)
    order = optical.shape[1]
    origin = .173
    modes = np.arange(-(order//2), order//2+1)
    coefficients = np.fft.fftshift(np.fft.fft(optical,axis=1),axes=1)/order
    b = resolve_backend(backend)
    for n, uniform in ((35,True),(16,True),(11,False)):
        angles = (np.arange(n)+.743)*2*np.pi/n + origin
        if not uniform:
            angles += rng.uniform(-.1,.1,n)
        lattice = rng.normal(size=(3,n,2,8)) + 1j*rng.normal(size=(3,n,2,8))
        w = np.exp(-2*(angles-.37)**2) + rng.random((3,n))*.31
        dense = np.einsum("nm,rmsp->rnsp",np.exp(1j*(angles[:,None]-origin)*modes),coefficients)
        expected = np.einsum("rn,rns->rs",w/w.sum(axis=1,keepdims=True),
                             abs(np.sum(dense*lattice,axis=-1))**2)
        for method in ("explicit","harmonic"):
            result = path_pair_intensity(optical,lattice,angles,weights=w,backend=backend,
                                         optical_start_rad=origin,method=method,pair_block=3)
            np.testing.assert_allclose(b.to_host(result.power),expected,rtol=1e-13,atol=1e-13)
            assert result.imaginary_peak<1e-12
    lattice = np.ones((1,33,1,2))
    cancelling = np.repeat([[[[1.,-1.]]]],9,axis=1)
    result = path_pair_intensity(cancelling,lattice,np.arange(33)*2*np.pi/33,backend=backend)
    np.testing.assert_array_equal(b.to_host(result.power),0.)


def test_discrete_path_pair_intensity():
    check_path_pairs("numpy")


@pytest.mark.gpu
def test_discrete_path_pair_intensity_cuda():
    check_path_pairs("cupy")
