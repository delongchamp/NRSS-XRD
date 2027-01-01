"""Reference ratios for detector and reflection observables."""

import numpy as np


def reference_ratio(xp, power, energies, reference_eV, *, valid=None):
    matches = np.flatnonzero(energies == reference_eV)
    if len(matches) != 1:
        raise ValueError("normalize_at_eV must occur exactly once within Energies")
    index = matches[0]
    reference = power[index]
    supported = reference > 0
    if valid is not None:
        supported = supported & valid[index]
    quotient = power / xp.where(supported, reference, 1)
    return xp.where(supported if valid is None else supported & valid, quotient, xp.nan)
