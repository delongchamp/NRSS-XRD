"""Support-mapped quadrature for isolated reciprocal lines on the Ewald sphere."""

from itertools import combinations
from functools import lru_cache

import numpy as np

from .conventions import wavelength_A
from .domains import profile_density
from .polarization import outgoing_analyzers
from .tracking import project_fields


def _axial_height(axis, rays):
    return .5 * np.sum((rays - axis)**2, axis=-1)


def _transverse_axes(axis):
    first = np.eye(3)[np.argmin(abs(axis))]
    first -= (first @ axis)*axis
    first /= np.linalg.norm(first)
    return np.stack([first, np.cross(axis, first)])


def _cap(center, k, radius):
    length = np.linalg.norm(center)
    offset = abs(length-k)
    if offset > radius or (offset == radius and length > 0):
        return None
    if length <= np.finfo(float).tiny:
        return np.array([1., 0., 0.]), 2., offset
    return center/length, min(2., (radius-offset)*(radius+offset)/(2*k*length)), offset


def _boundary_heights(axis, normals, levels, top):
    """Circle tangencies and vertices where the feasible azimuth intervals can change."""
    events = [0., top]
    eps = 32*np.finfo(float).eps
    for normal, level in zip(normals, levels, strict=True):
        tangent = axis - (axis @ normal)*normal
        norm = np.linalg.norm(tangent)
        if norm > eps:
            edge = level*normal
            span = np.sqrt(max(0., (1-level)*(1+level))) * tangent/norm
            events.extend(_axial_height(axis, [edge-span, edge+span]))
    for i, j in combinations(range(len(normals)), 2):
        cross = np.cross(normals[i], normals[j])
        sine = np.linalg.norm(cross)
        if sine <= eps:
            continue
        other = np.cross(cross/sine, normals[i])
        point = levels[i]*normals[i] + ((levels[j] - levels[i]*(normals[i] @ normals[j]))/sine)*other
        height = 1. - point @ point
        if height >= 0.:
            span = np.sqrt(height)*cross/sine
            events.extend(_axial_height(axis, [point-span, point+span]))
    return np.unique(np.clip(events, 0., top))


def _azimuth_intervals(t, axial, rhs_at_axis, transverse, bearing):
    rho = np.sqrt(t*(2-t))
    width = rho*transverse
    rhs = rhs_at_axis + t*axial
    if np.any(rhs > width):
        return ()
    cuts = (rhs > -width) & (width > 0.)
    if not cuts.any():
        return ((0., 2*np.pi),)
    half = np.arccos(np.clip(rhs[cuts]/width[cuts], -1., 1.))
    critical = np.unique(np.r_[0., (bearing[cuts]-half)%(2*np.pi),
                               (bearing[cuts]+half)%(2*np.pi), 2*np.pi])
    intervals = np.lib.stride_tricks.sliding_window_view(critical, 2)
    angle = intervals.mean(axis=1)
    good = np.all(np.cos(angle[:, None]-bearing[cuts]) * width[cuts] >= rhs[cuts], axis=1)
    return intervals[good]


def _angle(t):
    return 2*np.arcsin(np.sqrt(t/2))


def panel_support_planes(rectangle):
    """Four inward-facing ray half spaces with the supplied corner order."""
    normals = np.cross(rectangle, np.roll(rectangle, -1, axis=0))
    return normals / np.linalg.norm(normals, axis=-1, keepdims=True)


@lru_cache(maxsize=16)
def _gauss(order):
    return np.polynomial.legendre.leggauss(order)


def _intervals(left, right, angular_step, limit):
    span = (_angle(right) - _angle(left))/angular_step
    if span > limit:
        raise ArithmeticError("profile-scale radial partition exceeds the workspace")
    count = max(1, int(np.ceil(span)))
    if count == 1:
        return ((left, right),)
    angles = np.linspace(_angle(left), _angle(right), count + 1)
    turns = 2*np.sin(angles/2)**2
    turns[[0, -1]] = left, right
    return np.lib.stride_tricks.sliding_window_view(turns, 2)


def _rule(left, right, order, nodes, weights, axis, basis, angles, angular_step, limit):
    # The squared sine map regularizes tangencies at either radial endpoint.
    map_angle = (np.pi/4)*(nodes+1)
    t = left + (right-left)*np.sin(map_angle)**2
    jacobian = (right-left)*(np.pi/4)*np.sin(2*map_angle)
    rays, measures = [], []
    count = 0
    for height, dw in zip(t, jacobian*weights, strict=True):
        rho = np.sqrt(height*(2-height))
        for low, high in _azimuth_intervals(height, *angles):
            span = rho*(high-low)/angular_step
            if span > limit/order:
                raise ArithmeticError("profile-scale azimuth partition exceeds the workspace")
            tiles = max(1, int(np.ceil(span)))
            count += tiles*order
            if count > limit:
                raise ArithmeticError("profile-scale quadrature exceeds the workspace")
            half = (high-low)/(2*tiles)
            phi = low + half*(1 + nodes + 2*np.arange(tiles)[:, None])
            direction = np.stack([np.cos(phi).ravel(), np.sin(phi).ravel()], axis=-1)
            rays.append((1-height)*axis + rho*(direction @ basis))
            measures.append(dw*half*np.tile(weights, tiles))
    if not rays:
        return np.empty((0, 3)), np.empty(0)
    return np.concatenate(rays), np.concatenate(measures)


def _parts(axis, top, normals, levels, angular_step, limit):
    basis = _transverse_axes(axis)
    tangent = normals @ basis.T
    axial = normals @ axis
    angles = (axial, levels-axial, np.linalg.norm(tangent, axis=1),
              np.arctan2(tangent[:, 1], tangent[:, 0]))
    heights = _boundary_heights(axis, normals, levels, top)
    parts = []
    for left, right in zip(heights[:-1], heights[1:], strict=True):
        if not len(_azimuth_intervals(left + (right-left)/2, *angles)):
            continue
        parts.extend(_intervals(left, right, angular_step, limit))
        if len(parts) > limit:
            raise ArithmeticError("profile-scale partition exceeds the workspace")
    return parts, basis, angles


def panel_line_piece(rectangle, pixel):
    """Prepare reusable corner rays and a conservative enclosing angular disk."""
    normals = panel_support_planes(rectangle)
    rays = rectangle / np.linalg.norm(rectangle, axis=1, keepdims=True)
    center = rectangle.mean(axis=0)
    center /= np.linalg.norm(center)
    extent = np.linalg.norm(rays-center, axis=1).max()
    return pixel, normals, np.zeros(4), (rectangle, rays, center, extent)


def _planar_parts(rectangle, angular_step, limit):
    origin = rectangle[0]
    u = rectangle[1]-origin
    v = rectangle[3]-origin
    cross = np.cross(u, v)
    volume = cross @ origin
    distance = volume / np.linalg.norm(cross)
    counts = np.array([np.linalg.norm(u), np.linalg.norm(v)])/(angular_step*distance)
    if np.prod(np.maximum(1., counts)) > limit:
        raise ArithmeticError("profile-scale planar partition exceeds the workspace")
    nu, nv = np.maximum(1, np.ceil(counts).astype(int))
    if nu*nv > limit:
        raise ArithmeticError("profile-scale planar partition exceeds the workspace")
    parts = [
        (origin + i*u/nu + j*v/nv, u/nu, v/nv, volume/(nu*nv))
        for i in range(nu) for j in range(nv)
    ]
    return parts


def _planar_rule(part, nodes, weights):
    origin, u, v, volume = part
    xy = (nodes+1)/2
    points = (origin + xy[:, None, None]*u + xy[None, :, None]*v).reshape(-1, 3)
    length = np.linalg.norm(points, axis=1)
    return points/length[:, None], np.outer(weights, weights).ravel()*volume/(4*length**3)


def _signed_cap_integral(plan, axis, top, offset, normals, levels, rectangle, k, g, rotation, lab, fields, density,
                         limit):
    """Integrate a single signed order and pose without cancellation between contributors."""
    lines = plan.experiment.lines
    backend = plan.backend
    xp = backend.xp
    real = g.dtype
    angular_step = min(np.pi, 3*lines.profile.fwhm_Ainv.min()/k)
    n_fields = len(density) if fields is None else len(fields)
    if rectangle is None:
        parts, basis, angles = _parts(axis, top, normals, levels, angular_step, limit)
    else:
        parts = _planar_parts(rectangle, angular_step, limit)
    if not parts:
        return xp.zeros((2, n_fields), dtype=real), (0, 0, 0.)
    widths = xp.asarray(lines.profile.fwhm_Ainv, dtype=real)
    axes = xp.asarray(lines.profile.rotation, dtype=real)
    # If the entire profile lies below the smallest representable envelope,
    # zero can also be certified for a nonzero scattering tensor.
    sigma = lines.profile.fwhm_Ainv/np.sqrt(8*np.log(2))
    underflows = (lines.profile.lorentzian_fraction == 0
                  and -.5*(offset/max(sigma))**2 - np.log(np.sqrt(2*np.pi)*sigma).sum()
                  < np.log(np.nextafter(real.type(0), real.type(1))))
    order = lines.panel_quadrature_order
    previous = None
    while True:
        nodes, weight = _gauss(order)
        rows = []
        seen_profile = False
        for part in parts:
            if rectangle is None:
                rays, measures = _rule(*part, order, nodes, weight, axis, basis, angles, angular_step, limit)
            else:
                if order**2 > limit:
                    raise ArithmeticError("planar quadrature exceeds the workspace")
                rays, measures = _planar_rule(part, nodes, weight)
            if not len(rays):
                rows.append(xp.zeros((2, n_fields), dtype=real))
                continue
            q = xp.asarray(k*(rays-plan.beam.k_in), dtype=real)
            analyzer, _ = outgoing_analyzers(
                plan.beam.k_in, rays, plan.experiment.analyzer_basis, default="scattering_plane",
            )
            envelope = profile_density(xp, (q @ rotation-g) @ axes, widths, lines.profile.lorentzian_fraction)
            seen_profile |= bool(xp.any(envelope > 0))
            _, power = project_fields(xp, xp.broadcast_to(lab, (len(rays), 3, 3)),
                                      xp.asarray(analyzer, dtype=real), fields, density)
            rows.append(xp.einsum("r,r,rai->ai", xp.asarray(measures, dtype=real), envelope, power))
        actual = xp.stack(rows)
        if previous is not None and (seen_profile or underflows):
            integral = actual.sum(axis=0)
            error = abs(previous-actual)
            # Require both the integrated residual and the sum of absolute
            # local residuals to fit the same per-channel error budget.
            local = error.sum(axis=0)
            tolerance = (lines.panel_rtol or 1e-7)*integral
            if bool(xp.all(xp.isfinite(integral) & (local <= tolerance))):
                relative = xp.max(local / xp.where(integral > 0, integral, 1.))
                return integral, (order, len(parts), float(relative))
        if order == lines.panel_max_order:
            raise ArithmeticError(f"exhausted order {order} in {len(parts)} support partitions")
        previous = actual
        order = min(lines.panel_max_order, order + max(1, order//2))


def integrate_signed_apertures(plan, apertures, fields, density, sample, rotations, available, info):
    """Return adaptive native powers for ordered aperture pieces and a receipt."""
    from .panel_solve import _panel_scatter

    xp = plan.backend.xp
    n_fields = len(density) if fields is None else len(fields)
    lines = plan.experiment.lines
    table = plan.reflections
    normalization = (2*np.pi)**3 / abs(np.linalg.det(plan.crystal.cell_A))
    normalization *= lines.cells_per_domain if lines.total_cells is None else lines.total_cells
    host_rotations = plan.experiment.specimen_rotation @ plan.texture.rotations
    max_order = lines.panel_max_order
    limit = min(16384, plan.options["workspace_bytes"] // (256 + 32*n_fields))
    info.update(method="spherical_cap", status="resolved", max_accepted_order=0, subdivisions=0,
                maximum_relative_discrepancy=0., integrated_contributions=0)
    for scan, pieces in enumerate(apertures):
        k = 2*np.pi / wavelength_A(plan.energies[scan])
        ids = np.flatnonzero(table.supported[scan])
        if not len(ids):
            continue
        g = xp.asarray(table.q_xyz[ids], dtype=rotations.dtype)
        for pose in available:
            rotation = rotations[pose]
            lab_g = g @ rotation.T
            strength = _panel_scatter(plan, lab_g, scan, rotation, sample)
            nonzero = plan.backend.to_host(xp.any(strength != 0, axis=(1, 2)))
            for i, row in enumerate(ids):
                if not nonzero[i]:
                    continue
                center = k*plan.beam.k_in + host_rotations[pose] @ table.q_xyz[row]
                cap = _cap(center, k, lines.support_Ainv)
                if cap is None:
                    continue
                axis, top, _ = cap
                cap_chord = np.sqrt(2*top)
                eps = 64*np.finfo(float).eps
                for pixel, normals, levels, planar in pieces:
                    rectangle = None
                    if planar is not None:
                        corners, rays, middle, extent = planar
                        separation = np.linalg.norm(axis-middle)
                        if extent < np.sqrt(2.) and separation > extent+cap_chord+eps:
                            continue
                        if (separation+extent < cap_chord-eps
                                or top <= 1 and np.linalg.norm(rays-axis, axis=1).max() < cap_chord-eps):
                            rectangle = corners
                    try:
                        if limit < max_order:
                            raise ArithmeticError("workspace cannot fit the requested order")
                        value, (order, subdivisions, error) = _signed_cap_integral(
                            plan, *cap, normals, levels, rectangle, k, g[i], rotation, strength[i], fields, density, limit,
                        )
                    except ArithmeticError as exc:
                        sign = table.hkl[row].tolist()
                        raise ArithmeticError(
                            f"isolated-line integration at scan {scan}, aperture {pixel}, "
                            f"signed order {sign}, pose {pose}: unresolved ({exc})"
                        ) from exc
                    if order:
                        info["max_accepted_order"] = max(info["max_accepted_order"], order)
                        info["subdivisions"] += subdivisions
                        info["maximum_relative_discrepancy"] = max(info["maximum_relative_discrepancy"], error)
                        info["integrated_contributions"] += 1
                        yield scan, pixel, row, value*(normalization*plan.texture.weights[pose])
