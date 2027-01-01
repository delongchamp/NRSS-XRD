"""Evaluate a periodic Gaussian at the central and first reciprocal orders."""

import numpy as np

from NRSS_XRD import CoherenceDomain


def main():
    cell_A = np.diag([8., 5., 7.])
    q_Ainv = [[0., 0., 0.], [np.pi/4, 0., 0.], [-np.pi/4, 0., 0.]]
    domain = CoherenceDomain((20., 20., 20.), envelope="gaussian")
    result = domain.born(cell_A, [[0., 0., 0.]], q_Ainv, [1.+2j], reference="uniform")
    print(result.per_cell[:, 0, 0].real)
    print(result.diagnostics["algorithm"], result.diagnostics["lattice_lag_radius"])


if __name__ == "__main__":
    main()
