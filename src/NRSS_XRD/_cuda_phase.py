"""Lazy double-precision CUDA phase/source kernels for the compact trial."""

from functools import lru_cache

import numpy as np


SOURCE = r"""
#include <cuComplex.h>
extern "C" __global__ void contract(
    const double* q, const double* position, const cuDoubleComplex* kz,
    const double* depth, const cuDoubleComplex* sources,
    int sites, cuDoubleComplex* result
) {
    unsigned int ray = blockIdx.x;
    unsigned int tid = threadIdx.x;
    extern __shared__ cuDoubleComplex scratch[];
    cuDoubleComplex partial[12];
    for (int column = 0; column < 12; ++column) partial[column] = make_cuDoubleComplex(0., 0.);
    for (unsigned int j = tid; j < sites; j += blockDim.x) {
        double angle = kz[ray].x * depth[j] - (q[2*ray]*position[2*j] + q[2*ray+1]*position[2*j+1]);
        double s, c;
        sincos(angle, &s, &c);
        double decay = exp(-kz[ray].y * depth[j]);
        cuDoubleComplex phase = make_cuDoubleComplex(c*decay, s*decay);
        for (int column = 0; column < 12; ++column) {
            partial[column] = cuCadd(partial[column], cuCmul(phase, sources[12*j+column]));
        }
    }
    for (int column = 0; column < 12; ++column) {
        scratch[tid] = partial[column];
        __syncthreads();
        for (unsigned int width = blockDim.x / 2; width; width /= 2) {
            if (tid < width) scratch[tid] = cuCadd(scratch[tid], scratch[tid+width]);
            __syncthreads();
        }
        if (tid == 0) result[12*ray+column] = scratch[0];
        __syncthreads();
    }
}

extern "C" __global__ void phases(
    const double* q, const double* position, const cuDoubleComplex* kz,
    const double* depth, int rays, int sites, cuDoubleComplex* result
) {
    int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= rays*sites) return;
    int ray = pair / sites, j = pair % sites;
    double s, c;
    sincos(kz[ray].x * depth[j] - (q[2*ray]*position[2*j] + q[2*ray+1]*position[2*j+1]), &s, &c);
    double decay = exp(-kz[ray].y * depth[j]);
    result[pair] = make_cuDoubleComplex(c*decay,s*decay);
}
"""

@lru_cache(maxsize=8)
def _kernels(device):
    import cupy

    with cupy.cuda.Device(device):
        module = cupy.RawModule(code=SOURCE, options=("--std=c++11",))
        return tuple(module.get_function(name) for name in ("contract", "phases"))


def projected_phase(xp, q, position, height, depth, source):
    """Contract one finite-layer path, keeping source columns in complex128."""
    count, sites = len(q), len(position)
    arrays = tuple(xp.ascontiguousarray(x) for x in (q, position, height, depth))
    contract, phases = _kernels(xp.cuda.Device().id)
    if sites < 192:
        matrix = xp.empty((count, sites), dtype=xp.complex128)
        phases(((count*sites+127)//128,), (128,),
               (*arrays, np.int32(count), np.int32(sites), matrix))
        return matrix @ source
    threads = 128 if count <= 512 else 64
    result = xp.empty((count, 12), dtype=xp.complex128)
    contract((count,), (threads,), (*arrays, source, np.int32(sites), result), shared_mem=16*threads)
    return result
