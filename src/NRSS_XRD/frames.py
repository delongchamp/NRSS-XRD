"""Construct local chemical frames from explicit site and lattice-image selections."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from .conventions import frozen, real_array, rotation, unit_vector
from .crystal import Crystal


@dataclass(frozen=True, slots=True, eq=False)
class ChemicalFrame:
    """A local-to-crystal rotation, origin in Å and planarity RMS residual."""

    rotation: np.ndarray
    origin_A: np.ndarray
    rms_A: float
    sites: tuple[str, ...]

    def arrows(self, length_A=1.0):
        """Return the origin and XYZ axis endpoints for plotting in crystal space."""
        if not np.isfinite(length_A) or length_A <= 0:
            raise ValueError("length_A must be positive")
        endpoints = self.origin_A + length_A * self.rotation.T
        return self.origin_A.copy(), endpoints


def _positions(crystal, labels, images):
    if not isinstance(crystal, Crystal):
        raise TypeError("crystal must be a Crystal")
    if images is not None and not isinstance(images, Mapping):
        raise ValueError("images must map explicit site IDs to lattice translations")
    lookup = dict(zip(crystal.site_ids, crystal.positions_A, strict=True))
    missing = set(labels) - lookup.keys()
    if missing:
        raise ValueError(f"unknown frame site(s) {sorted(missing)}")
    coordinates = np.stack([lookup[label] for label in labels])
    if images:
        if crystal.cell_A is None:
            raise ValueError("images require a periodic cell")
        unknown = images.keys() - set(labels)
        if unknown:
            raise ValueError(f"images refer to sites outside the frame recipe: {sorted(unknown)}")
        for index, label in enumerate(labels):
            image = real_array(images.get(label, (0, 0, 0)), f"images[{label!r}]")
            if image.shape != (3,) or np.any(image != np.rint(image)):
                raise ValueError(f"images[{label!r}] must be an integer lattice translation")
            coordinates[index] += crystal.cell_A @ image
    return coordinates


def _matrix(x, normal):
    x = unit_vector(x, "local x anchor")
    perpendicular = normal - (normal @ x) * x
    if np.linalg.norm(perpendicular) < 1e-12 * np.linalg.norm(normal):
        raise ValueError("frame anchors are collinear")
    z = unit_vector(perpendicular, "local normal")
    return frozen(np.column_stack([x, np.cross(z, x), z]))


def bond_frame(crystal, origin, along, towards, *, images=None):
    """Point x along a directed bond and y toward the transverse reference site."""
    sites = (origin, along, towards)
    if len(set(sites)) != 3:
        raise ValueError("bond frame requires three distinct site IDs")
    start, end, reference = _positions(crystal, sites, images)
    x, offset = end - start, reference - start
    normal = np.cross(x, offset)
    return ChemicalFrame(_matrix(x, normal), frozen(start), 0.0, sites)


def plane_frame(crystal, plane, *, along, left_of_axis, images=None):
    """Fit a ring plane and resolve its sign with a directed chord and third site.

    x follows the projected chord from along[0] to along[1]. y points to
    left_of_axis. z is the signed x × y plane normal.
    """
    plane = tuple(plane)
    along = tuple(along)
    if len(plane) < 3 or len(set(plane)) != len(plane):
        raise ValueError("plane needs at least three distinct labeled sites")
    if len(along) != 2 or len(set((*along, left_of_axis))) != 3:
        raise ValueError("along and left_of_axis must identify three distinct sites")
    sites = tuple(dict.fromkeys((*plane, *along, left_of_axis)))
    positions = dict(zip(sites, _positions(crystal, sites, images), strict=True))
    points = np.stack([positions[label] for label in plane])
    center = points.mean(axis=0)
    offsets = points - center
    _, singular, basis = np.linalg.svd(offsets, full_matrices=False)
    if singular[1] <= 1e-12 * singular[0]:
        raise ValueError("plane sites are collinear")
    normal = basis[-1]
    chord = positions[along[1]] - positions[along[0]]
    x = chord - (chord @ normal) * normal
    reference = positions[left_of_axis] - positions[along[0]]
    handedness = np.cross(x, reference) @ normal
    if abs(handedness) <= 1e-12 * np.linalg.norm(x) * np.linalg.norm(reference):
        raise ValueError("left_of_axis does not resolve the sign of the plane normal")
    rms = float(np.sqrt(np.mean((offsets @ normal)**2)))
    return ChemicalFrame(_matrix(x, np.copysign(1., handedness) * normal), frozen(center), rms, sites)


def topology_frame(crystal, template, sites, *, images=None):
    """Resolve a reusable bond or ring-plane template against explicit site roles.

    A bond template supplies ``origin``, ``along`` and ``towards`` roles.
    A plane template supplies ``plane``, a pair of ``along`` roles and
    ``left_of_axis``. Assign the roles to one site ID each. A second role map
    can use the same template at another site or select a different neighbor.
    Images use actual site IDs and integer lattice translations.
    """
    if not isinstance(template, Mapping) or not isinstance(sites, Mapping):
        raise TypeError("template and sites must be mappings")

    def site(role):
        label = sites.get(role)
        if label is None:
            raise ValueError(f"unresolved topology role {role!r}")
        if not isinstance(label, str):
            raise ValueError(f"topology role {role!r} must resolve to exactly one site ID")
        return label

    kind = template.get("kind")
    if kind == "bond" and template.keys() == {"kind", "origin", "along", "towards"}:
        return bond_frame(crystal, *(site(template[role]) for role in ("origin", "along", "towards")), images=images)
    if kind == "plane" and template.keys() == {"kind", "plane", "along", "left_of_axis"}:
        return plane_frame(
            crystal, [site(role) for role in template["plane"]],
            along=[site(role) for role in template["along"]],
            left_of_axis=site(template["left_of_axis"]), images=images,
        )
    raise ValueError("topology template requires kind and all bond or plane roles")


def euler_zyz(alpha_deg, beta_deg, gamma_deg):
    """Return active Rz(alpha) Ry(beta) Rz(gamma) acting on column vectors."""
    return frozen(rotation((0, 0, 1), alpha_deg) @ rotation((0, 1, 0), beta_deg) @ rotation((0, 0, 1), gamma_deg))


def dft_axes(x, y, z):
    """Read three supplied local axes expressed in crystal Cartesian coordinates."""
    axes = np.column_stack([unit_vector(axis) for axis in (x, y, z)])
    if not np.allclose(axes.T @ axes, np.eye(3), atol=1e-10, rtol=0) or np.linalg.det(axes) <= 0:
        raise ValueError("DFT axes must define a proper orthonormal frame")
    return frozen(axes)
