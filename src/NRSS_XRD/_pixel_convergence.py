"""Per-channel acceptance of successive solid-angle quadrature estimates."""

import numpy as np


PIXEL_ABSOLUTE_TOLERANCE = 1e-14
REQUIRED_PASSES = 2


def successive_passes(stable, value, delta, absolute, relative):
    return stable + 1 if np.all(abs(delta) <= absolute + relative*abs(value)) else 0
