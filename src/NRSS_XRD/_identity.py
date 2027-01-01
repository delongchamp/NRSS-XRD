"""Array fingerprints used by layered and ensemble qualification."""

from hashlib import sha256


def array_identity(array):
    """Preserve the layered fingerprint's dtype, shape and native bytes."""
    return array.dtype.str, array.shape, sha256(array.tobytes()).hexdigest()
