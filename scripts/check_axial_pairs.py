"""Measure explicit shifted spin quadrature and bounded Bessel pairs."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from NRSS_XRD.axial_pairs import axial_pair_power
from NRSS_XRD.backends import resolve_backend


def run(backend):
    rng = np.random.default_rng(813)
    q = np.array([[0., 0.], [.006, .011], [.46, -.71], [-1.63, 2.9]])
    source = dict(uniform=None, shaped={0: 1., 2: .3*np.exp(-.31j), -2: .3*np.exp(.31j)})
    medium = resolve_backend(backend)
    xp = medium.xp
    results = []
    with medium.context():
        for sites in (1, 3, 12, 48):
            xy = rng.uniform(-22., 22., (sites, 2))
            xy[:2] = 0.
            shape = (sites, 5, len(q), 2, 2, 2)
            coefficients = rng.normal(size=shape)+1j*rng.normal(size=shape)
            for density in source:
                actual, leakage, bessel = None, None, []
                for k in range(4):
                    medium.synchronize()
                    start = perf_counter()
                    value, leakage = axial_pair_power(medium, xy, q, coefficients, density=source[density], block=8)
                    actual = medium.to_host(value)
                    if k:
                        bessel.append(perf_counter()-start)
                for nodes, shift in ((401, .37), (643, .713)):
                    theta = 2*np.pi*(np.arange(nodes)+shift)/nodes
                    rotations = np.stack([np.cos(theta), -np.sin(theta), np.sin(theta), np.cos(theta)], axis=-1)
                    phase = np.exp(-1j*np.einsum("txy,jy,rx->tjr", rotations.reshape(-1,2,2), xy, q))
                    basis = np.exp(1j*theta[:, None]*np.arange(-2, 3))
                    weights = np.ones(nodes) if density == "uniform" else 1+.6*np.cos(2*theta-.31)
                    direct = []
                    for k in range(4):
                        medium.synchronize()
                        start = perf_counter()
                        field = xp.einsum("tm,tjr,jmrabc->trabc", xp.asarray(basis), xp.asarray(phase),
                                          xp.asarray(coefficients), optimize=True)
                        expected = medium.to_host(xp.einsum("t,trabc->rab", xp.asarray(weights/weights.sum()),
                                                             abs(field)**2))
                        if k:
                            direct.append(perf_counter()-start)
                    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
                    results.append(dict(sites=sites, density=density, q=q.tolist(), spin_nodes=nodes, shift=shift,
                                        signed_residual=(actual-expected).tolist(), pre_real_imaginary=leakage,
                                        bessel_seconds=bessel, direct_seconds=direct))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=("numpy", "cupy"), required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.backend), indent=2, allow_nan=False)+"\n")
