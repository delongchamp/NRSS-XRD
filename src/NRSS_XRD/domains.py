"""Coherent finite repeats without expanding the atomic motif."""

from dataclasses import asdict, dataclass
from numbers import Integral, Real
from typing import Literal

import numpy as np

from .conventions import cell_matrix, frozen, real_array
from .texture import Texture


@dataclass(frozen=True, slots=True)
class FiniteSizing:
    """The host decisions that converted hard lengths into whole repeats."""

    requested_lengths_A: tuple[float | None, ...]
    explicit_counts: tuple[int | None, ...]
    directions: tuple[str | tuple[int, int, int], ...]
    pitch_A: tuple[float, ...]
    realized_lengths_A: tuple[float, ...]
    repeat_origin_extents_A: tuple[float, ...]
    units: Literal["angstrom"] = "angstrom"
    rounding: Literal["nearest_half_up_minimum_one"] = "nearest_half_up_minimum_one"


@dataclass(frozen=True, slots=True, eq=False, init=False)
class FiniteDomain:
    """Coherent translated copies of one motif in crystal coordinates.

    ``repeat_vectors_A`` has repeat vectors in columns. ``repeats`` gives
    one positive integer count per vector and ``origin_A`` translates all
    copies. Each copy has the same atomic motif, orientations and site weights.
    """

    repeats: np.ndarray
    repeat_vectors_A: np.ndarray
    origin_A: np.ndarray
    sizing: FiniteSizing | None

    def __init__(self, repeats, repeat_vectors_A, *, origin_A=(0, 0, 0)):
        counts = real_array(repeats, "repeats")
        if counts.shape != (3,) or np.any(counts != np.rint(counts)) or np.any((counts < 1) | (counts >= 2**53)):
            raise ValueError("repeats must supply three positive exactly representable integer counts")
        origin = real_array(origin_A, "origin_A")
        if origin.shape != (3,):
            raise ValueError("origin_A must be one Cartesian position")
        object.__setattr__(self, "repeats", frozen(counts.astype(np.int64)))
        object.__setattr__(self, "repeat_vectors_A", frozen(cell_matrix(repeat_vectors_A)))
        object.__setattr__(self, "origin_A", frozen(origin))
        object.__setattr__(self, "sizing", None)

    @classmethod
    def from_lengths(cls, lengths_A, repeat_vectors_A, *, counts=None,
                     directions=("a", "b", "c"), origin_A=(0, 0, 0)):
        """Choose whole-cell counts for three requested hard lengths in Å.

        Each slot takes a positive length or a positive integer from ``counts``.
        Use ``None`` for the unused value. Directions a, b and c measure the
        corresponding direct edge. An axial Miller triple measures the
        plane-normal pitch of a complete repeat, regardless of its order.

        Half ties round up and small positive lengths still yield one repeat.
        The origin stays fixed. For a centered repeat lattice, place it at
        ``-A @ (repeats - 1) / 2``, where A contains the cell vectors in columns.
        For example, ``FiniteDomain.from_lengths((100, 10, None), A,
        counts=(None, None, 1))`` uses one c repeat.
        """
        cell = cell_matrix(repeat_vectors_A)
        lengths = tuple(lengths_A)
        overrides = (None,)*3 if counts is None else tuple(counts)
        axes = tuple(directions)
        if len(lengths) != 3 or len(overrides) != 3 or len(axes) != 3:
            raise ValueError("lengths_A, counts and directions must each have three entries")

        pitch = np.linalg.norm(cell, axis=0)
        normals = None
        canonical = []
        for axis, (direction, label) in enumerate(zip(axes, "abc", strict=True)):
            if isinstance(direction, str):
                if direction != label:
                    raise ValueError(f"direction {direction!r} does not match axis {label}")
                canonical.append(label)
                continue
            miller = tuple(direction)
            if (len(miller) != 3 or any(isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral)
                                       for n in miller)
                    or not miller[axis] or any(n for i, n in enumerate(miller) if i != axis)):
                raise ValueError(f"a Miller direction must use only the {label} reciprocal axis")
            if normals is None:
                normals = np.linalg.norm(np.linalg.inv(cell), axis=1)
            pitch[axis] = 1/normals[axis]
            canonical.append(tuple(map(int, miller)))
        if not np.isfinite(pitch).all() or np.any(pitch <= 0):
            raise ValueError("whole-repeat pitches must be positive and representable in Å")

        resolved, requested, explicit = [], [], []
        for length, count, step in zip(lengths, overrides, pitch, strict=True):
            if (length is None) == (count is None):
                raise ValueError("each axis needs exactly one length or count")
            if length is not None:
                if isinstance(length, (bool, np.bool_)) or not isinstance(length, Real):
                    raise TypeError("lengths_A must contain real scalars in Å or None")
                length = float(length)
                if not np.isfinite(length) or length <= 0:
                    raise ValueError("each requested length must be finite and positive")
                numerator, denominator = length.as_integer_ratio()
                step_numerator, step_denominator = float(step).as_integer_ratio()
                numerator *= step_denominator
                denominator *= step_numerator
                repeats = max(1, (2*numerator + denominator)//(2*denominator))
            else:
                if isinstance(count, (bool, np.bool_)) or not isinstance(count, Integral):
                    raise TypeError("counts must contain integers or None")
                count = repeats = int(count)
            if not 1 <= repeats < 2**53:
                raise ValueError("repeats must be positive exactly representable counts below 2**53")
            resolved.append(repeats)
            requested.append(length)
            explicit.append(count)

        with np.errstate(over="ignore"):
            realized = pitch * resolved
        if not np.isfinite(realized).all():
            raise ValueError("realized lengths must be representable in Å")
        origin_extents = pitch * (np.asarray(resolved) - 1)
        domain = cls(resolved, cell, origin_A=origin_A)
        object.__setattr__(domain, "sizing", FiniteSizing(
            tuple(requested), tuple(explicit), tuple(canonical), tuple(pitch.tolist()),
            tuple(realized.tolist()), tuple(origin_extents.tolist()),
        ))
        return domain

    def provenance(self):
        """Return a serializable description of the geometry and its sizing request."""
        data = dict(repeats=self.repeats.tolist(), repeat_vectors_A=self.repeat_vectors_A.tolist(),
                    origin_A=self.origin_A.tolist())
        if self.sizing is not None:
            data["sizing"] = asdict(self.sizing)
        return data

    @property
    def copies(self):
        """Number of coherently translated motifs."""
        return int(self.repeats[0]) * int(self.repeats[1]) * int(self.repeats[2])

    def amplitude(self, q_xyz):
        """Evaluate the dimensionless shape amplitude at crystal q in angular Å⁻¹."""
        q = real_array(q_xyz, "q_xyz")
        if q.ndim == 0 or q.shape[-1] != 3:
            raise ValueError("q_xyz must end in a Cartesian axis of length three")
        return shape_amplitude(np, q, self)


def shape_amplitude(xp, q_xyz, domain, *, include_origin=True):
    """Evaluate a phase-preserving sine ratio on the active numerical backend."""
    vectors = xp.asarray(domain.repeat_vectors_A, dtype=q_xyz.dtype)
    counts = xp.asarray(domain.repeats, dtype=q_xyz.dtype)
    phase = q_xyz @ vectors / (2 * xp.pi)
    phase -= xp.rint(phase)
    per_axis = counts * xp.sinc(counts * phase) / xp.sinc(phase) * xp.exp(-1j * xp.pi * (counts - 1) * phase)
    amplitude = xp.prod(per_axis, axis=-1)
    if include_origin:
        origin = xp.asarray(domain.origin_A, dtype=q_xyz.dtype)
        amplitude *= xp.exp(-1j * (q_xyz @ origin))
    return amplitude


@dataclass(frozen=True, slots=True, eq=False, init=False)
class PeakProfile:
    """Unit-mass anisotropic reciprocal envelope for an isolated intensity peak.

    FWHM values use angular Å⁻¹ along the three principal axes. The optional
    proper rotation maps principal axes to reciprocal Cartesian coordinates.
    ``lorentzian_fraction`` mixes the unit-mass Gaussian and Lorentzian
    products. Zero gives Gaussian and one gives Lorentzian.
    """

    fwhm_Ainv: np.ndarray
    rotation: np.ndarray
    lorentzian_fraction: float

    def __init__(self, fwhm_Ainv, *, rotation=None, lorentzian_fraction=0.):
        widths = real_array(fwhm_Ainv, "fwhm_Ainv")
        fraction = real_array(lorentzian_fraction, "lorentzian_fraction")
        if widths.shape != (3,) or np.any(widths <= 0):
            raise ValueError("fwhm_Ainv must give three strictly positive widths")
        if fraction.ndim != 0 or not 0 <= fraction <= 1:
            raise ValueError("lorentzian_fraction must be between 0 and 1")
        object.__setattr__(self, "fwhm_Ainv", frozen(widths))
        object.__setattr__(self, "rotation", Texture.single(rotation).rotation)
        object.__setattr__(self, "lorentzian_fraction", float(fraction))

    def density(self, delta_q_xyz):
        """Evaluate the volume density at Cartesian offsets from the peak center."""
        q = real_array(delta_q_xyz, "delta_q_xyz")
        if q.ndim == 0 or q.shape[-1] != 3:
            raise ValueError("delta_q_xyz must end in three Cartesian components")
        return profile_density(np, q @ self.rotation, self.fwhm_Ainv, self.lorentzian_fraction)

    def bin_mass(self, x_edges, y_edges, z_edges):
        """Integrate principal-axis bins with finite-range tails left unnormalized."""
        from scipy.special import ndtr

        edges = [np.asarray(value, dtype=float) for value in (x_edges, y_edges, z_edges)]
        if any(item.ndim != 1 or len(item) < 2 or np.any(np.isnan(item)) or np.any(item[1:] <= item[:-1]) for item in edges):
            raise ValueError("each edge vector must be strictly increasing")
        fraction = self.lorentzian_fraction
        result = np.zeros(tuple(len(grid) - 1 for grid in edges))
        if fraction < 1:
            sigma = self.fwhm_Ainv / np.sqrt(8 * np.log(2))
            masses = []
            for grid, width in zip(edges, sigma, strict=True):
                standardized = grid / width
                masses.append(np.where(standardized[:-1] > 0, -np.diff(ndtr(-standardized)), np.diff(ndtr(standardized))))
            result += (1 - fraction) * np.einsum("i,j,k->ijk", *masses)
        if fraction > 0:
            masses = [np.diff(np.arctan(2 * grid / width)) / np.pi for grid, width in zip(edges, self.fwhm_Ainv, strict=True)]
            result += fraction * np.einsum("i,j,k->ijk", *masses)
        return result

    def lab_bin_mass(self, x_edges, y_edges, z_edges, *, atol=1e-11, rtol=1e-8, max_subdivisions=120):
        """Integrate the rotated density on finite reciprocal Cartesian boxes.

        Edges are angular Å⁻¹ offsets from the peak center along the target
        axes. The Gaussian uses a conditional laboratory-frame factorization.
        The Lorentzian product is clipped in standardized principal
        coordinates. Both integrate in marginal probability coordinates and
        split around modal slices. Missing tails stay unnormalized. An
        unresolved box raises RuntimeError naming the bin.
        """
        edges = tuple(real_array(e, "lab bin edges") for e in (x_edges, y_edges, z_edges))
        if any(e.ndim != 1 or len(e) < 2 or np.any(np.diff(e) <= 0) for e in edges):
            raise ValueError("each finite lab edge vector must be strictly increasing")
        absolute, relative = real_array([atol, rtol], "lab integral tolerances")
        if absolute <= 0 or relative <= 0 or type(max_subdivisions) is not int or max_subdivisions < 10:
            raise ValueError("give positive integral tolerances and max_subdivisions of at least 10")
        if np.array_equal(self.rotation, np.eye(3)):
            return self.bin_mass(*edges)
        result = np.empty(tuple(len(e)-1 for e in edges))
        for idx in np.ndindex(result.shape):
            bounds = np.array([e[i:i+2] for e, i in zip(edges, idx, strict=True)])
            try:
                parts = []
                for weight, cauchy, divisor in (
                    (1-self.lorentzian_fraction, False, np.sqrt(8*np.log(2))),
                    (self.lorentzian_fraction, True, 2.),
                ):
                    if weight > 0:
                        scale = self.fwhm_Ainv / divisor
                        integrate = _rotated_box if cauchy else _gaussian_box
                        parts.append(weight * integrate(
                            self.rotation, scale, bounds, absolute, relative, max_subdivisions,
                        ))
                result[idx] = sum(parts)
            except (ArithmeticError, RuntimeError) as exc:
                raise RuntimeError(f"reciprocal bin {idx} did not resolve at the requested tolerance: {exc}") from exc
        return result


def profile_density(xp, principal, fwhm, fraction):
    """Evaluate normalized profile products on a native array backend."""
    result = xp.zeros(principal.shape[:-1], dtype=principal.dtype)
    if fraction < 1:
        sigma = fwhm / np.sqrt(8 * np.log(2))
        result += (1 - fraction) * xp.prod(
            xp.exp(-0.5 * (principal / sigma)**2) / (np.sqrt(2 * np.pi) * sigma), axis=-1,
        )
    if fraction > 0:
        halfwidth = fwhm / 2
        result += fraction * xp.prod(1 / (np.pi * halfwidth * (1 + (principal / halfwidth)**2)), axis=-1)
    return result


def _tail(x, cauchy):
    """Survival probability on the nonnegative half of a symmetric marginal."""
    from scipy.special import ndtr

    return np.arctan2(1., x)/np.pi if cauchy else ndtr(-x)


def _interval_mass(a, b, cauchy):
    if a >= 0:
        return _tail(a, cauchy) - _tail(b, cauchy)
    if b <= 0:
        return _tail(-b, cauchy) - _tail(-a, cauchy)
    return 1 - _tail(-a, cauchy) - _tail(b, cauchy)


def _weighted_integral(func, lo, hi, breaks, cauchy, absolute, relative, cap):
    import warnings

    from scipy.integrate import IntegrationWarning, quad
    from scipy.special import ndtri

    total = 0.
    for sign, a, b in ((-1, max(0., -hi), -lo), (1, max(0., lo), hi)):
        if a >= b:
            continue
        pa, pb = _tail(b, cauchy), _tail(a, cauchy)
        if pb <= pa:
            continue
        physical = np.asarray(breaks)*sign
        points = _tail(physical[(physical > a) & (physical < b)], cauchy)
        points = np.unique(points[(points > pa) & (points < pb)])
        if len(points) >= cap:
            raise RuntimeError(f"{len(points)} breakpoints exceed the subdivision limit {cap}")
        with warnings.catch_warnings():
            warnings.simplefilter("error", IntegrationWarning)
            try:
                total += quad(lambda p: func(sign*(1/np.tan(np.pi*p) if cauchy else -ndtri(p))),
                              pa, pb, points=points,
                              epsabs=absolute/2, epsrel=relative, limit=cap)[0]
            except IntegrationWarning as exc:
                raise RuntimeError(str(exc)) from exc
    return total


def _gaussian_box(rotation, scale, bounds, absolute, relative, cap):
    """Integrate conditional normal slab probabilities without covariance subtraction."""
    scaled = rotation*scale
    marginals = np.hypot.reduce(scaled, axis=1)
    standard = bounds/marginals[:, None]
    order = np.argsort([_interval_mass(a, b, False) for a, b in standard])
    bounds = bounds[order]
    # QR keeps the narrow conditional widths in the factor instead of
    # obtaining them by subtracting nearly equal squared marginal scales.
    factor = np.linalg.qr(scaled[order].T, mode="r")
    factor = (np.sign(np.diag(factor))[:, None]*factor).T
    ax, ay, az = np.diag(factor)
    if not np.all(np.isfinite(factor)) or min(ax, ay, az) <= 0:
        raise ArithmeticError("Gaussian conditional widths are not representable")
    by, bx, cy = factor[1, 0], factor[2, 0], factor[2, 1]
    knots = np.array([-8., -4., -1., 0., 1., 4., 8.])
    z_edges = (bounds[2, :, None]-az*knots).ravel()
    x_breaks = []
    if by:
        x_breaks.extend(((bounds[1, :, None]-ay*knots)/by).ravel())
    if bx:
        x_breaks.extend(((z_edges[:, None]-cy*knots)/bx).ravel())
    # A clipped y boundary can cross a narrow conditional z slice between
    # the fixed y knots. Include those intersections as well.
    slope = bx-cy*by/ay
    if slope:
        x_breaks.extend(((z_edges[:, None]-cy*bounds[1]/ay)/slope).ravel())

    def slice_mass(x):
        lo, hi = (bounds[1]-by*x)/ay
        if not cy:
            return _interval_mass(lo, hi, False)*_interval_mass(*((bounds[2]-bx*x)/az), False)

        def line_mass(y):
            return _interval_mass(*((bounds[2]-bx*x-cy*y)/az), False)

        return _weighted_integral(
            line_mass, lo, hi, (z_edges-bx*x)/cy, False, absolute/8, relative/8, cap,
        )

    return _weighted_integral(slice_mass, *(bounds[0]/ax), x_breaks, False, absolute/2, relative/2, cap)


def _rotated_box(rotation, scale, bounds, absolute, relative, cap):
    # Express physical slab constraints in standardized principal coordinates.
    # Each row with z coefficient nonzero defines affine bounds on z(x,y).
    rows = rotation * scale
    corners = np.stack(np.meshgrid(*bounds, indexing="ij"), axis=-1).reshape(-1, 3) @ rotation / scale
    if not np.isfinite(corners).all() or not np.isfinite(rows).all():
        raise ArithmeticError("box extends beyond representable principal coordinates")
    x_min, y_min, _ = corners.min(axis=0)
    x_max, y_max, _ = corners.max(axis=0)
    index = rows[:, 2] != 0
    z_factor = rows[index, 2]
    yz_slope = -rows[index, 1]/z_factor
    y_constraints = rows[~index, 1]

    def slice_mass(x):
        shifted = bounds - rows[:, 0, None]*x
        intercept = shifted[index]/z_factor[:, None]
        lower, upper = intercept.min(axis=-1), intercept.max(axis=-1)
        # All lower/upper pairs must admit a common z, which yields y bounds.
        a = np.r_[y_constraints, -y_constraints, np.subtract.outer(yz_slope, yz_slope).ravel()]
        b = np.r_[shifted[~index, 1], -shifted[~index, 0], np.subtract.outer(upper, lower).T.ravel()]
        if np.any((a == 0) & (b < 0)):
            return 0.
        lo = max(y_min, np.max(b[a < 0]/a[a < 0], initial=-np.inf))
        hi = min(y_max, np.min(b[a > 0]/a[a > 0], initial=np.inf))
        if lo >= hi:
            return 0.
        i, j = np.triu_indices(len(z_factor), 1)
        usable = yz_slope[i] != yz_slope[j]
        i, j = i[usable], j[usable]
        denominator = yz_slope[i] - yz_slope[j]
        sloping = yz_slope != 0
        mode_crossings = (np.array([-1., 0., 1.])[:, None, None]-intercept[sloping])/yz_slope[sloping, None]
        splits = np.r_[(lower[j]-lower[i])/denominator, (upper[j]-upper[i])/denominator, mode_crossings.ravel()]

        def line_mass(y):
            delta = yz_slope*y
            a, b = (lower+delta).max(), (upper+delta).min()
            return max(0., _interval_mass(a, b, True)) if b > a else 0.

        return _weighted_integral(line_mass, lo, hi, splits, True, absolute/8, relative/8, cap)

    # Project intersections of the box edges with the principal y/z mode
    # bands. The extra x splits expose narrow interior slices.
    corners = corners.reshape(2, 2, 2, 3)
    x_breaks = [corners[..., 0].ravel()]
    for axis in range(3):
        start, stop = np.moveaxis(corners, axis, 0).reshape(2, 4, 3)
        for a, b in zip(start, stop, strict=True):
            delta = b-a
            for coordinate in (1, 2):
                if delta[coordinate]:
                    position = (np.array([-1., 0., 1.])-a[coordinate])/delta[coordinate]
                    x_breaks.append(a[0]+delta[0]*position[(position > 0) & (position < 1)])
    return _weighted_integral(slice_mass, x_min, x_max, np.concatenate(x_breaks), True, absolute/2, relative/2, cap)
