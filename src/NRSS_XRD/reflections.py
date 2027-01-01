"""Selection of signed reciprocal-lattice orders using the actual cell metric."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from .conventions import frozen, real_array, reciprocal_vectors, wavelength_A
from .crystal import Crystal


@dataclass(frozen=True, slots=True, eq=False)
class ReflectionTable:
    """One entry per signed hkl with separate geometric and scalar diagnostics.

    Multiplicity is the size of the signed reciprocal orbit under the space group.
    It describes an orbit and is not an intensity weight for explicit enumeration.
    """

    hkl: np.ndarray
    q_xyz: np.ndarray
    d_A: np.ndarray
    multiplicity: np.ndarray
    scalar_absent: np.ndarray
    supported: np.ndarray
    center_accessible: np.ndarray


def select_reflections(crystal, energy_eV, *, q_min_Ainv=0.0, q_max_Ainv=None, support_Ainv=0.0):
    """Enumerate orders with support within a radial detector window at any energy.

    The Ewald limit is 4π/λ. A nonzero support radius includes nearby orders
    through their envelope, with exact Ewald center accessibility recorded separately.
    """
    if not isinstance(crystal, Crystal) or crystal.cell_A is None:
        raise ValueError("select_reflections requires a crystal with cell_A")
    energies = np.atleast_1d(real_array(energy_eV, "energy_eV"))
    if energies.ndim != 1 or not len(energies):
        raise ValueError("energy_eV must be a nonempty scalar or vector")
    ewald = 4 * np.pi / wavelength_A(energies)
    if not np.isfinite(q_min_Ainv) or q_min_Ainv < 0:
        raise ValueError("q_min_Ainv must be finite and nonnegative")
    if q_max_Ainv is not None:
        if not np.isfinite(q_max_Ainv) or q_max_Ainv < q_min_Ainv:
            raise ValueError("q_max_Ainv must be finite and at least q_min_Ainv")
        ewald = np.minimum(ewald, q_max_Ainv)
    if not np.isfinite(support_Ainv) or support_Ainv < 0:
        raise ValueError("support_Ainv must be finite and nonnegative")
    upper = np.nextafter(ewald.max() + support_Ainv, np.inf)
    max_indexes = np.floor(upper * np.linalg.norm(crystal.cell_A, axis=0) / (2 * np.pi)).astype(int)
    hkl = np.asarray([
        h for h in product(*(range(-bound, bound + 1) for bound in max_indexes)) if any(h)
    ], dtype=np.int64).reshape(-1, 3)
    q_xyz = reciprocal_vectors(crystal.cell_A, hkl)
    magnitude = np.linalg.norm(q_xyz, axis=1)
    tolerance = np.spacing(np.maximum(ewald, 1)) * 4
    supported = (
        (magnitude[None, :] >= q_min_Ainv - support_Ainv - tolerance[:, None])
        & (magnitude[None, :] <= (ewald + support_Ainv + tolerance)[:, None])
        & ((ewald + tolerance) >= q_min_Ainv)[:, None]
    )
    use = supported.any(axis=0)
    hkl, q_xyz, magnitude, supported = hkl[use], q_xyz[use], magnitude[use], supported[:, use]
    center = (
        (magnitude[None, :] >= q_min_Ainv - tolerance[:, None])
        & (magnitude[None, :] <= (ewald + tolerance)[:, None])
        & ((ewald + tolerance) >= q_min_Ainv)[:, None]
    )
    multiplicity = np.ones(len(hkl), dtype=np.int64)
    absent = np.zeros(len(hkl), dtype=bool)
    if crystal.provenance is not None and len(crystal.provenance.operations) > 1:
        import gemmi

        operations = gemmi.GroupOps([gemmi.Op(operation) for operation in crystal.provenance.operations])
        for index, indices in enumerate(hkl.tolist()):
            multiplicity[index] = len({tuple(op.apply_to_hkl(indices)) for op in operations})
            absent[index] = operations.is_systematically_absent(indices)
    return ReflectionTable(
        *(frozen(x) for x in (hkl, q_xyz, 2 * np.pi / magnitude, multiplicity, absent, supported, center))
    )
