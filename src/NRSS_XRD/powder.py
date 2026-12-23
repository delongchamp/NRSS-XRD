"""Independent scalar finite-object isotropic powder reference."""

import numpy as np

from .conventions import real_array


def powder_debye(q_magnitude_Ainv, positions_A, factors, *, occupancy=None, u_iso_A2=None):
    """Return scalar SO(3)-averaged finite-object intensity in electron².

    Accept one scattering factor per site or a table (q, site). Each factor
    uses the reduced complex convention. Optional scalar U uses Å² and the
    supplied q magnitudes use angular Å⁻¹. Polarization and instrumental
    weighting are separate from this reference.
    """
    q = np.atleast_1d(real_array(q_magnitude_Ainv, "q_magnitude_Ainv"))
    positions = real_array(positions_A, "positions_A")
    if q.ndim != 1 or not len(q) or np.any(q < 0):
        raise ValueError("q_magnitude_Ainv must contain nonnegative magnitudes")
    if positions.ndim != 2 or positions.shape[1] != 3 or not len(positions):
        raise ValueError("positions_A must have shape (site, 3)")
    values = np.asarray(factors)
    if values.shape not in ((len(positions),), (len(q), len(positions))) or values.dtype.kind not in "fiuc" or not np.all(np.isfinite(values)):
        raise ValueError("factors must contain finite complex values with shape (site,) or (q, site)")
    occ = np.ones(len(positions)) if occupancy is None else real_array(occupancy, "occupancy")
    u = np.zeros(len(positions)) if u_iso_A2 is None else real_array(u_iso_A2, "u_iso_A2")
    if occ.shape != (len(positions),) or np.any((occ < 0) | (occ > 1)):
        raise ValueError("occupancy must give one population from 0 to 1 per site")
    if u.shape != (len(positions),) or np.any(u < 0):
        raise ValueError("u_iso_A2 must give a nonnegative displacement per site")
    weighted = values * occ * np.exp(-0.5 * q[:, None]**2 * u)
    distance = np.linalg.norm(positions[:, None] - positions, axis=-1)
    intensity = np.empty(len(q))
    for i, magnitude in enumerate(q):
        row = weighted[i]
        sinc = np.sinc(distance * (magnitude / np.pi))
        intensity[i] = np.vdot(row, sinc @ row).real
    return intensity
