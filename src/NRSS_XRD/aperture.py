"""Physical detector acceptance shared by planar and polar quadrature."""

from dataclasses import dataclass

import numpy as np

from .conventions import frozen, real_array


@dataclass(frozen=True, slots=True, eq=False, init=False)
class PanelAperture:
    """Detector readout and rectangular clipping in the panel's local millimeters.

    Local coordinates are measured from the panel reference point along
    its u and v axes. A physical bound may pass through a pixel. The same
    aperture can be sampled in panel coordinates or in outgoing polar
    coordinates around the beam.
    """

    panel: object
    roi: np.ndarray
    u_intervals_mm: np.ndarray
    v_intervals_mm: np.ndarray

    def __init__(self, panel, *, roi=None, u_mm=None, v_mm=None):
        from .detector import DetectorPanel

        if not isinstance(panel, DetectorPanel):
            raise TypeError("aperture requires a DetectorPanel")
        selected = np.ones(panel.shape, bool) if roi is None else np.asarray(roi)
        if selected.shape != panel.shape or selected.dtype.kind != "b":
            raise ValueError("roi must be a boolean array with the detector shape")
        if panel.beamstop_deg:
            raise ValueError("physical aperture integration requires a zero angular beamstop")
        object.__setattr__(self, "panel", panel)
        object.__setattr__(self, "roi", frozen(selected))
        for dim, bounds in enumerate((u_mm, v_mm)):
            n = panel.shape[1-dim]
            pitch = panel.pitch_mm[dim]
            lower = (np.arange(n) - panel.reference_pixel[dim] - .5) * pitch
            upper = lower + pitch
            if bounds is not None:
                bound = real_array(bounds, "panel-local aperture bounds")
                if bound.shape != (2,) or bound[1] <= bound[0]:
                    raise ValueError("panel-local aperture bounds must be increasing pairs")
                lower = np.maximum(lower, bound[0])
                upper = np.minimum(upper, bound[1])
            value = frozen(np.column_stack((lower, upper)))
            object.__setattr__(self, ("u_intervals_mm", "v_intervals_mm")[dim], value)

    @property
    def support(self):
        """Pixels with a nonempty clipped physical footprint in the ROI."""
        return (
            self.roi & (np.diff(self.v_intervals_mm, axis=-1) > 0)
            & (np.diff(self.u_intervals_mm, axis=-1).ravel() > 0)[None, :]
        )

    def corner_points(self, u, v):
        """Return four detector-plane vertices in counterclockwise order."""
        return (
            self.panel.reference_xyz_mm
            + u[..., [0, 1, 1, 0], None] * self.panel.u_hat
            + v[..., [0, 0, 1, 1], None] * self.panel.v_hat
        )

    def rectangles(self):
        """Coalesce connected selected pixels into disjoint physical rectangles."""
        selected = self.support & ~self.panel.mask
        active = {}
        rectangles = []
        for row, mask in enumerate(selected):
            boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False]))
            spans = {tuple(pair) for pair in boundaries.reshape(-1, 2)}
            for span in tuple(active):
                if span not in spans:
                    rectangles.append((*span, active.pop(span), row))
            for span in spans:
                active.setdefault(span, row)
        rectangles.extend((*span, start, len(selected)) for span, start in active.items())
        for u0, u1, v0, v1 in sorted(rectangles):
            yield self.corner_points(
                self.u_intervals_mm[[u0, u1 - 1], [0, 1]], self.v_intervals_mm[[v0, v1 - 1], [0, 1]],
            )


def _split_periodic(values, lower, upper):
    pivot = lower + (np.asarray(values) - lower) % (2*np.pi)
    interior = (pivot > lower + 1e-14) & (pivot < upper - 1e-14)
    return np.unique(np.r_[lower, pivot[interior], upper])


def polar_aperture_nodes(aperture, k, k_in, axes, radial_edges, azimuth_edges, radial_order, azimuth_order):
    """Use exact great-circle intersections to partition a clipped panel in polar bins."""
    mu, wmu = np.polynomial.legendre.leggauss(radial_order)
    az, waz = np.polynomial.legendre.leggauss(azimuth_order)
    radial = np.minimum(radial_edges / k, 2.)
    theta = 2*np.arcsin(radial/2)
    e1, e2 = axes
    shape = (len(theta) - 1, len(azimuth_edges) - 1)
    groups = [[] for _ in range(np.prod(shape))]
    for rectangle in aperture.rectangles():
        normals = np.cross(rectangle, np.roll(rectangle, -1, axis=0))
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
        a = normals @ k_in
        b1, b2 = normals @ e1, normals @ e2
        rho = np.hypot(b1, b2)
        direction = np.arctan2(b2, b1)
        projected = np.arctan2(rectangle @ e2, rectangle @ e1)
        for j, (lo, hi) in enumerate(zip(theta[:-1], theta[1:], strict=True)):
            if lo == hi:
                continue
            knots = list(projected)
            for edge in (lo, hi):
                if 0 < edge < np.pi:
                    rhs = -a*np.cos(edge)
                    lhs = rho*np.sin(edge)
                    cuts = (abs(rhs) < lhs)
                    angles = np.arccos(rhs[cuts]/lhs[cuts])
                    knots.extend(direction[cuts] + angles)
                    knots.extend(direction[cuts] - angles)
            for i, (left, right) in enumerate(zip(azimuth_edges[:-1], azimuth_edges[1:], strict=True)):
                segments = _split_periodic(knots, left, right)
                for low, high in zip(segments[:-1], segments[1:], strict=True):
                    phi = (high + low + (high-low)*az)/2
                    plane = np.cos(phi)[:, None]*e1 + np.sin(phi)[:, None]*e2
                    for p, width in zip(plane, (high-low)*waz/2, strict=True):
                        b = normals @ p
                        boundary = np.arctan2(-a, b) % np.pi
                        good = (boundary > lo) & (boundary < hi)
                        limits = np.unique(np.r_[lo, boundary[good], hi])
                        mid = (limits[1:] + limits[:-1])/2
                        usable = np.all(a*np.cos(mid[:, None]) + b*np.sin(mid[:, None]) >= -1e-14, axis=1)
                        for t0, t1 in zip(limits[:-1][usable], limits[1:][usable], strict=True):
                            x0, x1 = 2*np.sin(t0/2)**2, 2*np.sin(t1/2)**2
                            x = (x0 + x1 + (x1-x0)*mu)/2
                            rays = (1-x[:, None])*k_in + np.sqrt(np.maximum(0., x*(2-x)))[:, None]*p
                            groups[j*shape[1] + i].append((rays, width*(x1-x0)*wmu/2))
    counts = [sum(len(w) for _, w in group) for group in groups]
    largest = max(1, *counts)
    rays = np.broadcast_to(k_in, (len(groups), largest, 3)).copy()
    weight = np.zeros((len(groups), largest))
    for i, group in enumerate(groups):
        start = 0
        for p, w in group:
            stop = start + len(w)
            rays[i, start:stop], weight[i, start:stop] = p, w
            start = stop
    return rays.reshape(-1, 3), weight.reshape(*shape, largest)
