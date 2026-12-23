"""Physical panel and reciprocal detector geometry in right-handed lab XYZ."""

from dataclasses import dataclass

import numpy as np

from .conventions import frozen, real_array, reciprocal_A, unit_vector, wavelength_A
from .experiments import Beam


def _paired(values, name, *, positive=False):
    array = real_array(values, name)
    if array.shape != (2,) or (positive and np.any(array <= 0)):
        raise ValueError(f"{name} must contain two {'positive ' if positive else ''}numbers")
    return array


def _solid_angle(vertices):
    """Sum two exact ray-triangle solid angles for a planar pixel."""
    answer = np.zeros(vertices.shape[:-2])
    for a, b, c in ((0, 1, 2), (0, 2, 3)):
        A, B, C = (vertices[..., index, :] for index in (a, b, c))
        triple = np.sum(A * np.cross(B, C), axis=-1)
        terms = 1 + np.sum(A * B, axis=-1) + np.sum(B * C, axis=-1) + np.sum(C * A, axis=-1)
        answer += 2 * np.arctan2(np.abs(triple), terms)
    return answer


def _directions(points):
    norm = np.linalg.norm(points, axis=-1, keepdims=True)
    if np.any(norm <= 0):
        raise ValueError("detector rays require a positive distance from the sample")
    return points / norm


@dataclass(frozen=True, slots=True, eq=False, init=False)
class DetectorPanel:
    """A rectangular physical detector with zero-based pixel-center indices.

    Shape is (v, u). Pitch and reference pixel take (u, v). The reference
    point and unit axes use lab XYZ. A true mask value identifies an inactive pixel.
    """

    shape: tuple[int, int]
    reference_xyz_mm: np.ndarray
    reference_pixel: np.ndarray
    pitch_mm: np.ndarray
    u_hat: np.ndarray
    v_hat: np.ndarray
    mask: np.ndarray
    beamstop_deg: float

    def __init__(
        self, shape, reference_xyz_mm, pitch_mm, *, reference_pixel=None,
        u_hat=(1, 0, 0), v_hat=(0, 1, 0), mask=None, beamstop_deg=0.0,
    ):
        requested = _paired(shape, "shape", positive=True)
        if np.any(requested != np.rint(requested)):
            raise ValueError("shape must contain integer (v, u) pixel counts")
        shape_vu = tuple(int(n) for n in requested)
        origin = real_array(reference_xyz_mm, "reference_xyz_mm")
        if origin.shape != (3,):
            raise ValueError("reference_xyz_mm must have shape (3,)")
        axes_u, axes_v = unit_vector(u_hat, "u_hat"), unit_vector(v_hat, "v_hat")
        if abs(axes_u @ axes_v) > 1e-12:
            raise ValueError("u_hat and v_hat must be perpendicular")
        if np.cross(axes_u, axes_v) @ origin <= 0:
            raise ValueError("u_hat × v_hat must face from the sample through the panel")
        center = (requested[::-1] - 1) / 2 if reference_pixel is None else _paired(reference_pixel, "reference_pixel")
        pitch = _paired(pitch_mm, "pitch_mm", positive=True)
        disabled = np.zeros(shape_vu, bool) if mask is None else np.asarray(mask)
        if disabled.shape != shape_vu or disabled.dtype.kind != "b":
            raise ValueError("mask must be a boolean array with the detector shape")
        stop = real_array(beamstop_deg, "beamstop_deg")
        if stop.ndim != 0 or not 0 <= stop < 180:
            raise ValueError("beamstop_deg must be between 0 and 180 degrees")
        object.__setattr__(self, "shape", shape_vu)
        object.__setattr__(self, "reference_xyz_mm", frozen(origin))
        object.__setattr__(self, "reference_pixel", frozen(center))
        object.__setattr__(self, "pitch_mm", frozen(pitch))
        object.__setattr__(self, "u_hat", frozen(axes_u))
        object.__setattr__(self, "v_hat", frozen(axes_v))
        object.__setattr__(self, "mask", frozen(disabled))
        object.__setattr__(self, "beamstop_deg", float(stop))

    def geometry(self, beam, energy_eV, *, roi=None, mask_direct=True):
        """Return physical ray coordinates, q over ordered energies and a fixed ROI."""
        import xarray as xr

        if not isinstance(beam, Beam):
            raise TypeError("beam must be a Beam")
        energies = np.atleast_1d(real_array(energy_eV, "energy_eV"))
        if energies.ndim != 1 or not len(energies):
            raise ValueError("energy_eV must be a nonempty vector")
        uu, vv = self.pitch_mm
        u, v = np.arange(self.shape[1]), np.arange(self.shape[0])
        u_mm, v_mm = uu * (u - self.reference_pixel[0]), vv * (v - self.reference_pixel[1])
        points = (
            self.reference_xyz_mm + u_mm[None, :, None] * self.u_hat + v_mm[:, None, None] * self.v_hat
        )
        out = _directions(points)
        u_edge = uu * (np.arange(self.shape[1] + 1) - self.reference_pixel[0] - 0.5)
        v_edge = vv * (np.arange(self.shape[0] + 1) - self.reference_pixel[1] - 0.5)
        edges = _directions(self.reference_xyz_mm + u_edge[None, :, None] * self.u_hat + v_edge[:, None, None] * self.v_hat)
        vertices = np.stack([edges[:-1, :-1], edges[:-1, 1:], edges[1:, 1:], edges[1:, :-1]], axis=-2)
        solid = _solid_angle(vertices)
        angle = np.arctan2(np.linalg.norm(np.cross(beam.k_in, out), axis=-1), out @ beam.k_in)
        illuminated = np.rad2deg(angle) > self.beamstop_deg if (mask_direct or self.beamstop_deg > 0) else np.ones(self.shape, bool)
        active = ~self.mask
        selection = np.ones(self.shape, bool) if roi is None else np.asarray(roi)
        if selection.shape != self.shape or selection.dtype.kind != "b":
            raise ValueError("roi must be a boolean array with the detector shape")
        wave_number = 2 * np.pi / wavelength_A(energies)
        q = wave_number[:, None, None, None] * (out - beam.k_in)
        q_edges = wave_number[:, None, None, None] * (edges - beam.k_in)
        phi = np.rad2deg(np.arctan2(out[..., 1], out[..., 0]))
        elevation = np.rad2deg(np.arcsin(np.clip(out[..., 2], -1, 1)))
        panel_axes = ("v", "u")
        scan_axes = ("scan",) + panel_axes
        dataset = xr.Dataset(
            {
                "valid": (scan_axes, np.broadcast_to(illuminated & active & selection, q.shape[:3])),
                "illuminated": (scan_axes, np.broadcast_to(illuminated, q.shape[:3])),
                "detector_active": (panel_axes, active),
                "roi": (panel_axes, selection),
                "solid_angle_sr": (panel_axes, solid, {"units": "sr"}),
            },
            coords={
                "scan": np.arange(len(energies)), "energy_eV": ("scan", energies, {"units": "eV"}),
                "u": u, "v": v, "u_mm": ("u", u_mm), "v_mm": ("v", v_mm), "xyz": ["x", "y", "z"],
                "position_xyz_mm": (panel_axes + ("xyz",), points, {"units": "mm"}),
                "k_in_unit": ("xyz", beam.k_in),
                "k_out_unit": (panel_axes + ("xyz",), out),
                "q_lab_xyz": (scan_axes + ("xyz",), q, {"units": "A^-1", "frame": "laboratory"}),
                "q_lab_corners_xyz": (
                    ("scan", "v_edge", "u_edge", "xyz"), q_edges,
                    {"units": "A^-1", "frame": "laboratory"},
                ),
                "q_parallel": (scan_axes, np.linalg.norm(q[..., :2], axis=-1), {"units": "A^-1"}),
                "q_z": (scan_axes, q[..., 2], {"units": "A^-1"}),
                "out_azimuth_deg": (panel_axes, phi, {"units": "degree"}),
                "exit_angle_deg": (panel_axes, elevation, {"units": "degree"}),
                "incidence_angle_deg": ((), -np.rad2deg(np.arcsin(beam.k_in[2])), {"units": "degree"}),
            },
        )
        return dataset


def reciprocal_detector(q_xyz, energy_eV, beam, *, unit="A^-1", closure_rtol=1e-10):
    """Map virtual signed q rays to the elastic Ewald surface with a validity mask."""
    import xarray as xr

    q = np.atleast_2d(reciprocal_A(q_xyz, unit))
    energies = np.atleast_1d(real_array(energy_eV, "energy_eV"))
    if q.ndim != 2 or q.shape[-1] != 3 or energies.ndim != 1 or not len(energies):
        raise ValueError("q_xyz must have shape (N, 3) and energy_eV must be a nonempty vector")
    if not isinstance(beam, Beam):
        raise TypeError("beam must be a Beam")
    tolerance = real_array(closure_rtol, "closure_rtol")
    if tolerance.ndim != 0 or tolerance < 0:
        raise ValueError("closure_rtol must be a nonnegative scalar")
    wave_number = 2 * np.pi / wavelength_A(energies)
    k_out = beam.k_in + q[None, :, :] / wave_number[:, None, None]
    mask = np.abs(np.linalg.norm(k_out, axis=-1) - 1) <= tolerance
    dims = ("scan", "ray")
    return xr.Dataset(
        {"valid": (dims, mask)},
        coords={
            "scan": np.arange(len(energies)), "energy_eV": ("scan", energies, {"units": "eV"}),
            "ray": np.arange(len(q)), "xyz": ["x", "y", "z"],
            "q_lab_xyz": (("ray", "xyz"), q, {"units": "A^-1", "frame": "laboratory"}),
            "k_out_unit": (dims + ("xyz",), np.where(mask[..., None], k_out, np.nan)),
        },
    )
