"""Weighted crystal-to-specimen orientations and inverse-pole constructions."""

from dataclasses import dataclass

import numpy as np

from .conventions import cell_matrix, frozen, real_array, reciprocal_vectors, rotation, unit_vector


def _unit_rows(values, name):
    vectors = np.atleast_2d(real_array(values, name))
    if vectors.ndim != 2 or vectors.shape[1] != 3 or not len(vectors):
        raise ValueError(f"{name} must have shape (N, 3)")
    lengths = np.linalg.norm(vectors, axis=1)
    if np.any((lengths == 0) | ~np.isfinite(lengths)):
        raise ValueError(f"{name} must contain nonzero finite directions")
    return vectors / lengths[:, None]


def _vectors_to_axis(poles, datum):
    """Orient each pole to +z using the declared projected datum for +x."""
    reference = unit_vector(datum, "roll datum")
    x = reference - (poles @ reference)[:, None] * poles
    lengths = np.linalg.norm(x, axis=1)
    singular = np.flatnonzero(lengths < 1e-12)
    if singular.size:
        raise ValueError(f"roll datum is parallel to inverse pole rows {singular.tolist()}; rebase those rows")
    x /= lengths[:, None]
    return np.stack([x, np.cross(poles, x), poles], axis=1)


def _uniform_angles(count):
    _node_count(count)
    return np.linspace(0., 360., count, endpoint=False)


def _node_count(count):
    if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError("orientation node count must be a positive integer")


@dataclass(frozen=True, slots=True, eq=False, init=False)
class Texture:
    """Discrete probability masses over proper active crystal-to-specimen rotations.

    ``rotations`` has shape (pose, 3, 3). The sum of normalized ``weights``
    is one. ``valid`` retains the original support without renormalizing the
    accepted probability. Axes for spin are Cartesian in the specimen.
    """

    rotations: np.ndarray
    weights: np.ndarray
    valid: np.ndarray
    input_weight_sum: float

    def __init__(self, rotation=None, *, weights=None, valid=None):
        matrices = np.eye(3) if rotation is None else real_array(rotation, "texture rotation")
        if matrices.shape == (3, 3):
            matrices = matrices[None]
        if (
            matrices.ndim != 3 or matrices.shape[1:] != (3, 3) or not len(matrices)
            or not np.allclose(matrices.swapaxes(-1, -2) @ matrices, np.eye(3), rtol=0, atol=1e-12)
            or np.any(np.linalg.det(matrices) <= 0)
        ):
            raise ValueError("texture rotation must be a proper orthonormal matrix for every pose")
        count = len(matrices)
        weights = np.ones(count) if weights is None else real_array(weights, "texture weights")
        total = weights.sum()
        if weights.shape != (count,) or np.any(weights < 0) or not np.isfinite(total) or total <= 0:
            raise ValueError("texture weights must be nonnegative per pose with positive finite sum")
        support = np.ones(count, bool) if valid is None else np.asarray(valid)
        if support.shape != (count,) or support.dtype.kind != "b":
            raise ValueError("texture valid must be one boolean per pose")
        object.__setattr__(self, "rotations", frozen(matrices))
        object.__setattr__(self, "weights", frozen(weights / total))
        object.__setattr__(self, "valid", frozen(support))
        object.__setattr__(self, "input_weight_sum", float(total))

    @property
    def rotation(self):
        """Return the active matrix for a supported single-pose texture."""
        if len(self.rotations) != 1 or not self.valid[0]:
            raise ValueError("this observable requires one supported texture pose")
        return self.rotations[0]

    @property
    def coverage(self):
        """Total valid probability mass before any aperture is applied."""
        return float(self.weights[self.valid].sum())

    @classmethod
    def single(cls, rotation=None):
        """Describe a single crystal pose with unit probability."""
        return cls(rotation)

    @classmethod
    def from_quaternions(cls, quaternions_wxyz, *, weights=None, valid=None):
        """Read nonzero, scalar-first active quaternions and normalize their lengths."""
        from scipy.spatial.transform import Rotation

        values = np.atleast_2d(real_array(quaternions_wxyz, "quaternions_wxyz"))
        if values.ndim != 2 or values.shape[1] != 4 or not len(values):
            raise ValueError("quaternions_wxyz must have shape (N, 4)")
        scale = np.max(abs(values), axis=1)
        if np.any(scale == 0):
            raise ValueError("quaternions_wxyz must have nonzero lengths")
        return cls(Rotation.from_quat(values / scale[:, None], scalar_first=True).as_matrix(), weights=weights, valid=valid)

    @classmethod
    def spin(cls, axis, angles_deg, *, base_rotation=None, weights=None, valid=None):
        """Rotate one base pose by the supplied angles about an explicit specimen axis."""
        angles = np.atleast_1d(real_array(angles_deg, "spin angles"))
        if angles.ndim != 1 or not len(angles):
            raise ValueError("spin angles must be a nonempty sequence")
        base = cls.single(base_rotation).rotation
        axis = unit_vector(axis, "spin axis")
        return cls(np.stack([rotation(axis, angle) @ base for angle in angles]), weights=weights, valid=valid)

    @classmethod
    def powder_2d(cls, n_spin=None, *, axis=(0, 0, 1), base_rotation=None, base=None,
                  method=None, rtol=None, atol=None):
        """Average specimen spin continuously, or use exactly ``n_spin`` discrete poses.

        The axis is Cartesian in the specimen. For continuous spin, ``base``
        supplies a finite outer Texture including its signed poses and masses.
        Alternatively give one ``base_rotation``. Continuous solver options
        apply only when the node count is omitted.
        """
        if n_spin is not None:
            if any(value is not None for value in (base, method, rtol, atol)):
                raise ValueError("base, method and tolerances require continuous spin without n_spin")
            return cls.spin(axis, _uniform_angles(n_spin), base_rotation=base_rotation)
        if base is not None and base_rotation is not None:
            raise ValueError("give either base or base_rotation")
        return Powder2D(
            cls.single(base_rotation) if base is None else base, axis=axis,
            method="auto" if method is None else method, rtol=1e-7 if rtol is None else rtol,
            atol=1e-10 if atol is None else atol,
        )

    @classmethod
    def fiber(cls, crystal_axis, specimen_axis, n_spin, *, crystal_datum, specimen_datum):
        """Align a signed crystal pole to a specimen axis and spin uniformly about it."""
        source = _vectors_to_axis(_unit_rows(crystal_axis, "crystal_axis"), crystal_datum)
        target = _vectors_to_axis(_unit_rows(specimen_axis, "specimen_axis"), specimen_datum)
        if len(source) != 1 or len(target) != 1:
            raise ValueError("fiber axes must each be a single direction")
        return cls.powder_2d(n_spin, axis=specimen_axis, base_rotation=target[0].T @ source[0])

    @classmethod
    def powder_3d(cls, n_polar, n_azimuth, n_spin):
        """Quadrature of Haar measure on SO(3) with Gauss nodes on cos(beta)."""
        _node_count(n_polar)
        polar, mass = np.polynomial.legendre.leggauss(n_polar)
        azimuth = [rotation((0, 0, 1), angle) for angle in _uniform_angles(n_azimuth)]
        spin = [rotation((0, 0, 1), angle) for angle in _uniform_angles(n_spin)]
        tilt = [rotation((0, 1, 0), angle) for angle in np.rad2deg(np.arccos(polar))]
        rotations = np.asarray(azimuth)[None, :, None] @ np.asarray(tilt)[:, None, None] @ np.asarray(spin)[None, None, :]
        return cls(rotations.reshape(-1, 3, 3), weights=np.repeat(mass / (2 * n_azimuth * n_spin), n_azimuth * n_spin))

    @classmethod
    def from_inverse_poles(
        cls, poles, *, roll_deg, crystal_datum, weights=None, conditional_weights=None, valid=None,
    ):
        """Expand crystal directions for the film normal and conditional specimen azimuth.

        ``poles`` are signed Cartesian rows. Give solid-angle masses through
        ``weights``. ``roll_deg`` can be shared across poles or shaped
        (pole, azimuth). Conditional rows are separately normalized.
        """
        axes = _unit_rows(poles, "inverse poles")
        base = _vectors_to_axis(axes, crystal_datum)
        angles = real_array(roll_deg, "roll_deg")
        if angles.ndim == 1:
            angles = np.broadcast_to(angles, (len(axes), len(angles)))
        if angles.ndim != 2 or angles.shape[0] != len(axes) or not angles.shape[1]:
            raise ValueError("roll_deg needs shared angles or one row of angles per pole")
        conditional = np.ones(angles.shape) if conditional_weights is None else real_array(conditional_weights, "conditional_weights")
        if conditional.shape == (angles.shape[1],):
            conditional = np.broadcast_to(conditional, angles.shape)
        if conditional.shape != angles.shape:
            raise ValueError("conditional_weights must match the azimuth grid")
        totals = conditional.sum(axis=-1, keepdims=True)
        if np.any(conditional < 0) or np.any(~np.isfinite(totals) | (totals <= 0)):
            raise ValueError("each conditional azimuth row needs nonnegative finite mass with positive sum")
        parent = cls(base, weights=weights, valid=valid)
        matrices = np.array([[rotation((0, 0, 1), angle) @ anchor for angle in row] for anchor, row in zip(base, angles, strict=True)])
        mass = (parent.weights[:, None] * (conditional / totals)).ravel()
        result = cls(matrices.reshape(-1, 3, 3), weights=mass, valid=np.repeat(parent.valid, angles.shape[1]))
        object.__setattr__(result, "input_weight_sum", parent.input_weight_sum)
        return result

    @classmethod
    def mixture(cls, textures, populations):
        """Mix texture distributions using explicit probability or population masses."""
        textures = tuple(textures)
        if textures and all(isinstance(item, Powder2D) for item in textures):
            first = textures[0]
            if any(not np.array_equal(item.axis, first.axis) or
                   (item.method, item.rtol, item.atol) != (first.method, first.rtol, first.atol)
                   for item in textures[1:]):
                raise ValueError("continuous textures in a mixture must share an axis, method and tolerances")
            return Powder2D(cls.mixture((item.base for item in textures), populations), axis=first.axis,
                            method=first.method, rtol=first.rtol, atol=first.atol)
        if not textures or not all(isinstance(value, cls) for value in textures):
            raise TypeError("textures must be a nonempty sequence of discrete or compatible continuous textures")
        populations = real_array(populations, "populations")
        if populations.shape != (len(textures),):
            raise ValueError("populations must have one entry per texture")
        return cls(
            np.concatenate([item.rotations for item in textures]),
            weights=np.concatenate([mass * texture.weights for mass, texture in zip(populations, textures, strict=True)]),
            valid=np.concatenate([item.valid for item in textures]),
        )

    def symmetrized(self, operations):
        """Expand declared proper symmetries of the optically decorated crystal."""
        symmetry = Texture(operations).rotations
        matrices = self.rotations[:, None] @ symmetry[None]
        result = Texture(
            matrices.reshape(-1, 3, 3), weights=np.repeat(self.weights / len(symmetry), len(symmetry)),
            valid=np.repeat(self.valid, len(symmetry)),
        )
        object.__setattr__(result, "input_weight_sum", self.input_weight_sum)
        return result

    def pole_vectors(self, crystal_directions):
        """Return signed specimen unit vectors indexed by texture pose and pole."""
        poles = _unit_rows(crystal_directions, "crystal_directions")
        return np.einsum("nij,kj->nki", self.rotations, poles)

    def inverse_pole_vectors(self, specimen_normal=(0, 0, 1)):
        """Return the crystal-frame specimen normal for every pose, including masked rows."""
        normal = unit_vector(specimen_normal, "specimen_normal")
        return normal @ self.rotations

    def grain_preview(self, *, limit=12):
        """Export evenly spaced input rows with axes, absolute masses and validity."""
        import xarray as xr

        _node_count(limit)
        rows = np.linspace(0, len(self.weights)-1, min(limit, len(self.weights)), dtype=int)
        return xr.Dataset(
            {
                "crystal_to_specimen": (("pose", "specimen_xyz", "crystal_axis"), self.rotations[rows]),
                "probability_mass": ("pose", self.weights[rows]),
                "valid": ("pose", self.valid[rows]),
            },
            coords={"pose": rows, "specimen_xyz": list("xyz"), "crystal_axis": list("xyz")},
            attrs={"input_weight_sum": self.input_weight_sum, "valid_texture_mass": self.coverage},
        )

    def pole_figure(self, cell_A, indices, chi_edges_rad, azimuth_edges_rad, *, kind="hkl",
                    specimen_normal=(0, 0, 1), azimuth_zero=(1, 0, 0), fold=False):
        """Bin signed reciprocal normals or direct axes on the specimen sphere.

        Angles use radians and right-handed azimuth about the declared normal.
        Set fold=True to invert negative-hemisphere vectors for display. The
        random reference density is 1/(4π) per sr, or 1/(2π) when folded.
        Probability uses all input poses as its denominator, including masked
        poses and mass outside the chosen aperture.
        """
        import xarray as xr

        lattice = cell_matrix(cell_A)
        rows = np.atleast_2d(real_array(indices, "indices"))
        if rows.ndim != 2 or rows.shape[1] != 3 or not len(rows):
            raise ValueError("indices must have shape (pole, 3)")
        if kind == "hkl" and np.all(rows == np.rint(rows)):
            crystal_poles = reciprocal_vectors(lattice, rows)
        elif kind == "uvw":
            crystal_poles = rows @ lattice.T
        else:
            raise ValueError("kind must be hkl with integer indices, or uvw")
        if not isinstance(fold, (bool, np.bool_)):
            raise ValueError("fold must be boolean")
        chi = real_array(chi_edges_rad, "chi_edges_rad")
        phi = real_array(azimuth_edges_rad, "azimuth_edges_rad")
        for edges in (chi, phi):
            if edges.ndim != 1 or len(edges) < 2 or np.any(np.diff(edges) <= 0):
                raise ValueError("angular edges must be one-dimensional and strictly increasing")
        limit = np.pi/2 if fold else np.pi
        if chi[0] < 0 or chi[-1] > limit or phi[-1] - phi[0] > 2*np.pi:
            raise ValueError("angular edges extend beyond the selected sphere")
        z = unit_vector(specimen_normal, "specimen_normal")
        x = _vectors_to_axis(z[None], azimuth_zero)[0, 0]
        y = np.cross(z, x)
        poles = self.pole_vectors(crystal_poles)[self.valid]
        height = poles @ z
        if fold:
            poles = np.where(height[..., None] < 0, -poles, poles)
            height = abs(height)
        px, py = poles @ x, poles @ y
        tilt = np.arctan2(np.hypot(px, py), height)
        azimuth = np.where(np.hypot(px, py) < 1e-15, 0., np.arctan2(py, px))
        azimuth = phi[0] + np.remainder(azimuth - phi[0], 2*np.pi)
        mass = np.stack([np.histogram2d(tilt[:, i], azimuth[:, i], (chi, phi), weights=self.weights[self.valid])[0]
                         for i in range(len(rows))])
        # Difference of cosines in a form that preserves narrow polar bins.
        solid_angle = 2*np.sin((chi[1:] + chi[:-1])/2)[:, None] * np.sin(np.diff(chi)/2)[:, None] * np.diff(phi)
        covered = mass.sum(axis=(1, 2))
        reference = 1 / (2*np.pi if fold else 4*np.pi)
        dims = ("pole", "chi_bin", "azimuth_bin")
        return xr.Dataset(
            {
                "pole_indices": (("pole", "index_component"), rows),
                "probability_mass": (dims, mass, {"units": "1"}),
                "density_per_sr": (dims, mass / solid_angle, {"units": "sr^-1"}),
                "density_mrd": (dims, mass / (solid_angle*reference), {"units": "1"}),
                "solid_angle_sr": (dims[1:], solid_angle, {"units": "sr"}),
                "covered_mass": ("pole", covered),
                "missing_mass": ("pole", np.maximum(0., 1 - covered)),
                "specimen_normal": ("xyz", z),
                "azimuth_zero": ("xyz", x),
            },
            coords={"pole": np.arange(len(rows)), "xyz": list("xyz"),
                    "chi_edges_rad": ("chi_edge", chi, {"units": "rad"}),
                    "azimuth_edges_rad": ("azimuth_edge", phi, {"units": "rad"})},
            attrs={"kind": kind, "frame": "specimen", "hemisphere_folded": int(fold),
                   "azimuth_sense": "right-handed about specimen_normal",
                   "random_density_per_sr": reference, "valid_texture_mass": self.coverage,
                   "input_weight_sum": self.input_weight_sum},
        )


@dataclass(frozen=True, slots=True, eq=False, init=False)
class Powder2D:
    """Uniform continuous spin of a finite population about a specimen axis."""

    base: Texture
    axis: np.ndarray
    method: str
    rtol: float
    atol: float

    def __init__(self, base, *, axis=(0, 0, 1), method="auto", rtol=1e-7, atol=1e-10):
        if not isinstance(base, Texture):
            raise TypeError("continuous spin base must be a discrete Texture")
        if method not in ("auto", "direct", "fourier_bessel", "split_fft"):
            raise ValueError("continuous spin method must be auto, direct, fourier_bessel or split_fft")
        for name, value in (("rtol", rtol), ("atol", atol)):
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.floating, np.integer))
                    or not np.isfinite(value) or value < 0):
                raise ValueError(f"continuous spin {name} must be a finite nonnegative number")
        if rtol >= 1 or (rtol == 0 and atol == 0):
            raise ValueError("require rtol < 1 and a positive rtol or atol")
        object.__setattr__(self, "base", base)
        object.__setattr__(self, "axis", frozen(unit_vector(axis, "spin axis")))
        object.__setattr__(self, "method", method)
        object.__setattr__(self, "rtol", float(rtol))
        object.__setattr__(self, "atol", float(atol))

    @property
    def coverage(self):
        """Total valid outer probability mass."""
        return self.base.coverage

    @property
    def rotation(self):
        """Continuous spin has no single rotation."""
        raise ValueError("continuous spin has no single pose; use .base for the outer poses")


def joint_tilt_directions(cell_A, hkl, tilts_deg, branch):
    """Recover signed inverse poles from joint tilts of two distinct reciprocal poles.

    The sign of the component along g0 × g1 is given by ``branch`` (±1).
    Each paired tilt is an angle in [0°, 180°] relative to the film normal.
    """
    poles = _unit_rows(reciprocal_vectors(cell_A, hkl), "joint reciprocal poles")
    if len(poles) != 2:
        raise ValueError("joint tilts require exactly two reciprocal poles")
    normal = np.cross(*poles)
    length = np.linalg.norm(normal)
    if length < 1e-10:
        raise ValueError("joint reciprocal poles must be independent")
    tilts = np.atleast_2d(real_array(tilts_deg, "joint tilts"))
    if tilts.ndim != 2 or tilts.shape[1] != 2 or not len(tilts) or np.any((tilts < 0) | (tilts > 180)):
        raise ValueError("joint tilts must supply a pair in [0, 180] degrees per node")
    branch = real_array(branch, "joint branch")
    if branch.ndim > 1 or (branch.ndim == 1 and branch.shape != (len(tilts),)) or np.any(abs(branch) != 1):
        raise ValueError("joint branch must give +1 or -1 for every tilt pair")
    in_plane = np.linalg.solve(poles @ poles.T, np.cos(np.deg2rad(tilts)).T).T @ poles
    off_plane = 1 - np.sum(in_plane**2, axis=1)
    bad = np.flatnonzero(off_plane < -1e-11)
    if bad.size:
        raise ValueError(f"joint tilt pairs at rows {bad.tolist()} are impossible in the reciprocal metric")
    return in_plane + (branch * np.sqrt(np.maximum(off_plane, 0)))[:, None] * (normal / length)
