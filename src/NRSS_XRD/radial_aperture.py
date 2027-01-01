"""Physical momentum windows over grazing-exit detector footprints."""

from dataclasses import dataclass, field

import numpy as np

from .conventions import frozen, real_array, unit_vector, wavelength_A
from .line_aperture import _gauss


@dataclass(frozen=True, slots=True, eq=False)
class RadialAperture:
    """An inclusive interval in the magnitude of q in angular Å⁻¹ before detector response.

    Moving windows use each incident energy and direction. To hold the
    detector acceptance fixed, supply both reference_energy_eV and
    reference_k_in. The exact method integrates the modeled intensity over
    the accepted footprint. Whole-pixel selection uses the window test at
    the pixel center. Fractional selection weights center density by the
    accepted solid angle and requires an accessible center.
    """

    bounds_Ainv: tuple
    method: str = "resolved"
    reference_energy_eV: float | None = None
    reference_k_in: np.ndarray | None = None
    _cache: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        bounds = real_array(self.bounds_Ainv, "radial bounds")
        if bounds.shape != (2,) or not 0 <= bounds[0] < bounds[1]:
            raise ValueError("radial bounds must be increasing and nonnegative")
        object.__setattr__(self, "bounds_Ainv", tuple(bounds))
        if self.method not in ("whole_pixel", "fractional", "resolved"):
            raise ValueError("radial aperture must be whole_pixel, fractional or resolved")
        if (self.reference_energy_eV is None) != (self.reference_k_in is None):
            raise ValueError("a fixed aperture requires both reference energy and direction")
        if self.reference_energy_eV is not None:
            energy = real_array(self.reference_energy_eV, "reference_energy_eV")
            if energy.ndim or energy <= 0:
                raise ValueError("reference_energy_eV must be a positive scalar")
            object.__setattr__(self, "reference_energy_eV", float(energy))
            object.__setattr__(self, "reference_k_in", frozen(unit_vector(self.reference_k_in, "reference_k_in")))

    def identity(self):
        """Return the angular Å⁻¹ bounds, footprint method and optional fixed reference geometry."""
        return dict(bounds_Ainv=self.bounds_Ainv, method=self.method, reference_energy_eV=self.reference_energy_eV,
                    reference_k_in=None if self.reference_k_in is None else self.reference_k_in.tolist(),
                    stage="before_response")

    def prepare(self, panel, beam, energy_eV, *, roi=None):
        """Prepare an immutable geometry snapshot reusable across optical contrasts."""
        if roi is not None:
            roi = np.asarray(roi)
            if roi.shape != panel.shape or roi.dtype.kind != "b":
                raise ValueError("roi must be a boolean mask with detector shape")
            roi = frozen(roi)
        energy = float(energy_eV) if self.reference_energy_eV is None else self.reference_energy_eV
        direction = beam.k_in if self.reference_k_in is None else self.reference_k_in
        identity = (panel, energy, tuple(direction), None if roi is None else roi.tobytes())
        cached = self._cache.get(identity)
        if cached is None:
            cached = _prepare(panel, beam, energy_eV, self, roi)
            self._cache[identity] = cached
            if len(self._cache) > 8:
                self._cache.pop(next(iter(self._cache)), None)
        return cached

    def release(self):
        """Release cached detector geometry. Existing snapshots remain valid."""
        self._cache.clear()


def _quadratic_roots(a, b, c):
    """Roots in the local millimeter coordinates of a detector pixel."""
    if a == 0.:
        return () if b == 0. else (-c/b,)
    discriminant = b*b-4*a*c
    if discriminant < 0.:
        return ()
    lead = -.5*(b+np.copysign(np.sqrt(discriminant), b))
    return (-b/(2*a),) if lead == 0. else (lead/a, c/lead)


@dataclass(frozen=True, slots=True, eq=False)
class _Crossing:
    center: np.ndarray
    axes: np.ndarray
    axis: np.ndarray
    k: float
    bounds: tuple
    half_v: float
    distance: float
    parts: tuple

    def _coefficients(self, point, cosine):
        h = point @ self.axis
        v = self.axes[1] @ self.axis
        return v*v-cosine**2, 2*(h*v-cosine**2*(point @ self.axes[1])), h*h-cosine**2*(point @ point)

    def _intervals(self, u):
        point = self.center+u*self.axes[0]
        boundary = [-self.half_v, self.half_v]
        if self.axes[1, 2] != 0.:
            boundary.append(-point[2]/self.axes[1, 2])
        for q in self.bounds:
            cosine = 1-.5*(q/self.k)**2
            if -1 <= cosine <= 1:
                boundary.extend(_quadratic_roots(*self._coefficients(point, cosine)))
        cuts = sorted({v for v in boundary if -self.half_v <= v <= self.half_v})
        for v0, v1 in zip(cuts[:-1], cuts[1:], strict=True):
            p = point+.5*(v0+v1)*self.axes[1]
            q = self.k*np.linalg.norm(p/np.linalg.norm(p)-self.axis)
            if p[2] > 0 and self.bounds[0] <= q <= self.bounds[1]:
                yield point, v0, v1

    def _u_nodes(self, order, subdivisions=1):
        nodes, weights = _gauss(order)
        parts = [edge for a, b in self.parts
                 for edge in zip(np.linspace(a, b, subdivisions+1)[:-1],
                                 np.linspace(a, b, subdivisions+1)[1:], strict=True)]
        for u0, u1 in parts:
            # The sine map also smooths a square-root tangent at either endpoint.
            phase = np.pi*nodes/2
            mid = (u0+u1)/2
            span = (u1-u0)/2
            for u, mass in zip(mid+span*np.sin(phase), weights*span*np.pi/2*np.cos(phase), strict=True):
                for point, low, high in self._intervals(u):
                    yield point, low, high, mass

    def area(self, order):
        answer = 0.
        for p, low, high, weight in self._u_nodes(order):
            shift = p @ self.axes[1]
            base = (p-shift*self.axes[1]) @ (p-shift*self.axes[1])
            ends = np.asarray([low, high])+shift
            primitive = self.distance*ends/(base*np.sqrt(base+ends**2))
            answer += weight*(primitive[1]-primitive[0])
        return answer

    def quadrature(self, order, *, subdivisions=(1, 1)):
        nodes, weights = _gauss(order)
        parts_u, parts_v = subdivisions
        if parts_v > 1:
            offsets = (2*np.arange(parts_v)+1-parts_v)/parts_v
            nodes = (offsets[:, None]+nodes/parts_v).ravel()
            weights = np.tile(weights/parts_v, parts_v)
        rays, mass = [], []
        for p, low, high, weight in self._u_nodes(order, parts_u):
            span = (high-low)/2
            v = (high+low)/2+span*nodes
            xyz = p+v[:, None]*self.axes[1]
            norm = np.linalg.norm(xyz, axis=-1)
            rays.append(xyz/norm[:, None])
            mass.append(weight*span*self.distance/norm**3*weights)
        if not rays:
            return np.empty((0, 3)), np.empty(0)
        return np.concatenate(rays), np.concatenate(mass)


@dataclass(frozen=True, slots=True, eq=False)
class PixelApertureGeometry:
    """Selected physical area, center coverage and boundary-rule diagnostics."""

    full_solid_angle_sr: np.ndarray
    accepted_solid_angle_sr: np.ndarray
    center_selected: np.ndarray
    computable_center: np.ndarray
    relative_area_residual: np.ndarray
    _boundary: object

    @property
    def accepted_fraction(self):
        """Fraction of each full pixel solid angle accepted by the aperture."""
        return np.divide(self.accepted_solid_angle_sr, self.full_solid_angle_sr,
                         out=np.zeros_like(self.full_solid_angle_sr), where=self.full_solid_angle_sr > 0)

    @property
    def lost_solid_angle_sr(self):
        """Removed solid angle per pixel, in steradians."""
        return self.full_solid_angle_sr-self.accepted_solid_angle_sr


def _crossing(axis, bounds, position, axes, pitch, k):
    hu, hv = pitch/2
    u_axis, v_axis = axes
    points = [-hu, hu]
    if u_axis[2] != 0.:
        points.extend([-(position[2]+v*v_axis[2])/u_axis[2] for v in (-hv, hv)])
    up, vp, h = u_axis @ axis, v_axis @ axis, position @ axis
    # Conic coefficients in local two-dimensional coordinates. Break at
    # side intersections and discriminant zeros before selecting intervals.
    pu, pv, pp = position @ u_axis, position @ v_axis, position @ position
    for q in bounds:
        cosine = 1-.5*(q/k)**2
        if not -1 <= cosine <= 1:
            continue
        c2 = cosine**2
        a, d = vp*vp-c2, up*up-c2
        b1, b0 = 2*up*vp, 2*(h*vp-c2*pv)
        c1, c0 = 2*(h*up-c2*pu), h*h-c2*pp
        for v in (-hv, hv):
            points.extend(_quadratic_roots(d, b1*v+c1, a*v*v+b0*v+c0))
        points.extend(_quadratic_roots(b1*b1-4*a*d, 2*b0*b1-4*a*c1, b0*b0-4*a*c0))
        if v_axis[2] != 0.:
            x, y = -u_axis[2]/v_axis[2], -position[2]/v_axis[2]
            points.extend(_quadratic_roots(a*x*x+b1*x+d, 2*a*x*y+b1*y+b0*x+c1,
                                           a*y*y+b0*y+c0))
    cuts = sorted({p for p in points if -hu <= p <= hu})
    return _Crossing(frozen(position), frozen(axes), frozen(axis), k, bounds, hv,
                     np.cross(u_axis, v_axis) @ position, tuple(zip(cuts[:-1], cuts[1:], strict=True)))


def _prepare(panel, beam, energy, aperture, roi):
    from types import MappingProxyType
    from .pixel_integral import _footprint

    if panel.beamstop_deg:
        raise ValueError("a radial pixel aperture requires zero angular beamstop")
    geometry = panel.geometry(beam, [energy], roi=roi)
    axis = beam.k_in if aperture.reference_k_in is None else aperture.reference_k_in
    k = 2*np.pi/wavelength_A(energy if aperture.reference_energy_eV is None else aperture.reference_energy_eV)
    lower, upper = aperture.bounds_Ainv
    centers = geometry.k_out_unit.values
    q = k*np.linalg.norm(centers-axis, axis=-1)
    center = geometry.roi.values & (q >= lower) & (q <= upper)
    computable = geometry.roi.values & ~panel.mask & (centers[..., 2] > 0.)
    full = np.where(geometry.roi.values & ~panel.mask, geometry.solid_angle_sr.values, 0.)
    accepted = np.zeros(panel.shape)
    residual = np.full(panel.shape, np.nan)
    boundary = {}
    axes = np.stack([panel.u_hat, panel.v_hat])
    positions = geometry.position_xyz_mm.values
    offsets = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])*panel.pitch_mm @ axes
    rectangle = positions[..., None, :]+offsets
    low_z, high_z = rectangle[..., 2].min(axis=-1), rectangle[..., 2].max(axis=-1)
    for v, u in np.argwhere((full > 0.) & (low_z < 0.)):
        _, _, full[v, u] = _footprint(positions[v, u], axes, panel.pitch_mm)
    full[high_z <= 0.] = 0.
    if aperture.method == "whole_pixel":
        accepted = np.where(center & computable, full, 0.)
        residual[full > 0.] = 0.
    else:
        vertices = rectangle/np.linalg.norm(rectangle, axis=-1, keepdims=True)
        extent = np.linalg.norm(vertices-centers[..., None, :], axis=-1).max(axis=-1)
        # A convex cone corresponding to the hemisphere-truncated pixel is
        # enclosed by the cone through its furthest corner.
        extent = np.where(extent < np.sqrt(2.), extent, 2.)
        margin = 64*np.finfo(float).eps*k
        inside = (q-k*extent-margin >= lower) & (q+k*extent+margin <= upper)
        outside = (q+k*extent+margin < lower) | (q-k*extent-margin > upper) | (lower >= 2*k)
        accepted[inside] = full[inside]
        residual[(inside | outside) & (full > 0.)] = 0.
        for v, u in np.argwhere((full > 0.) & ~inside & ~outside):
            status = _crossing(axis, (lower, upper), positions[v, u], axes, panel.pitch_mm, k)
            previous = status.area(9)
            for order in (17, 25, 33, 49, 65):
                area = status.area(order)
                error = abs(area-previous)/full[v, u]
                if error <= 1e-10:
                    accepted[v, u] = min(area, full[v, u])
                    residual[v, u] = error
                    if area > 0.:
                        boundary[v, u] = status
                    break
                previous = area
            else:
                raise ArithmeticError(f"radial aperture area unresolved at pixel v/u {v}/{u}")
    return PixelApertureGeometry(frozen(full), frozen(accepted), frozen(center), frozen(computable), frozen(residual),
                                 MappingProxyType(boundary))
