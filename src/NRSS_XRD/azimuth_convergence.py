"""Independent positional and optical checks for a periodic azimuth average."""

from dataclasses import dataclass
import json

import numpy as np

from .conventions import frozen, real_array
from .domains import FiniteDomain

_TAU = 2 * np.pi
_SHIFTS = (.870, .317, .203, .601, .743, .519, .149, .907)


class AzimuthConvergenceError(RuntimeError):
    """An angular average could not be verified within its requested limits.

    The diagnostics attribute records the tolerances, completed levels and
    failed checks. A failed integral has no verified power result.
    """

    def __init__(self, reason, diagnostics):
        super().__init__(reason)
        self.diagnostics = {**diagnostics, "resolved": False, "reason": reason}


@dataclass(frozen=True, slots=True, eq=False)
class PreparedAzimuthQuadrature:
    """A resolved discrete quadrature snapshot for one unchanged direct plan.

    Both accepted and shifted grids have immutable stored weights. Replays
    retain the sampled density snapshot and use the original beam, response,
    analyzer and domain. To change inputs, prepare and verify a fresh snapshot.
    """

    azimuth_rad: np.ndarray
    weights: np.ndarray
    challenge_azimuth_rad: np.ndarray
    challenge_weights: np.ndarray
    _plan: object
    _identity: tuple
    _inputs: tuple
    _diagnostics_json: str

    @property
    def diagnostics(self):
        """Return a fresh copy of the preparation's independent audit history."""
        return json.loads(self._diagnostics_json)

    def run(self):
        """Evaluate the accepted quadrature on the original native backend."""
        from .azimuth import AzimuthResult

        if not _same_quadrature_owner(self._plan, self._identity):
            raise ValueError("the direct azimuth plan changed; prepare and verify a fresh quadrature")
        domain, fields, coherency, analyzer = self._inputs
        result = self._plan.run(self.azimuth_rad, weights=self.weights, domain=domain, fields=fields,
                                coherency=coherency, analyzer_basis=analyzer)
        diagnostics = {**self.diagnostics, **result.diagnostics, "angular_mode": "continuous",
                       "quadrature_reused": True, "positional_evaluations": 1,
                       "returned_rays": result.diagnostics["executed_rays"]}
        return AzimuthResult(result.power, None, diagnostics)

    def revalidate_response(self, contrast, *, texture=None, probe_counts=None):
        """Check an edited response with independently shifted direct grids.

        The stack, geometry, field, analyzer and domain remain those of
        this snapshot. Pass the original deterministic density for a
        nonuniform snapshot. If the proposed grid fails, use a newly
        resolved direct integral under the original tolerance and cap.
        """
        from .azimuth import AzimuthResult

        if not _same_quadrature_owner(self._plan, self._identity):
            raise ValueError("the direct azimuth plan changed; prepare and verify a fresh quadrature")
        if texture is None:
            texture = 1.
        previous = self.diagnostics
        for angles, weights in (
            (self.azimuth_rad, self.weights), (self.challenge_azimuth_rad, self.challenge_weights),
        ):
            same, _, _ = _texture_weights(texture, angles)
            if same is None or not np.allclose(same, weights, rtol=2e-13, atol=1e-16):
                raise ValueError("response revalidation requires the frozen texture density")
        domain, fields, coherency, analyzer = self._inputs
        common = dict(domain=domain, fields=fields, coherency=coherency, analyzer_basis=analyzer)
        new_plan = self._plan.with_response(contrast)
        try:
            proposal = new_plan.run(self.azimuth_rad, weights=self.weights, **common)
            proposed = new_plan.backend.to_host(proposal.power)
            challenge = new_plan.run(self.challenge_azimuth_rad, weights=self.challenge_weights, **common)
            valid = new_plan.plan.valid
            tolerance = previous["requested_positional_tolerance"]
            cap = previous["max_nodes"]
            origin = previous["start_rad"]
            if probe_counts is None:
                count = len(self.azimuth_rad)
                counts = [min(cap, count+12), min(cap, 2*count+3)]
            else:
                counts = [_node_count(n, "probe_counts", 3) for n in probe_counts]
                if len(counts) < 2 or len(set(counts)) != len(counts) or max(counts) > cap:
                    raise ValueError("give at least two distinct probe counts within the quadrature cap")
            alternate = new_plan.backend.to_host(challenge.power)
            checks = [dict(nodes=len(self.challenge_azimuth_rad), change=_difference(proposed, alternate, valid))]
            safe = _passes(checks[-1]["change"], tolerance/2)
            for i, count in enumerate(counts):
                angle = origin + _TAU*(np.arange(count) + _SHIFTS[(i+4) % len(_SHIFTS)])/count
                weights, _, _ = _texture_weights(texture, angle)
                if weights is None:
                    checks.append(dict(nodes=count, failure="grid sampled zero density"))
                    safe = False
                    continue
                measured = new_plan.backend.to_host(new_plan.run(angle, weights=weights, **common).power)
                row = dict(nodes=count, change=_difference(proposed, measured, valid),
                           previous_probe_change=_difference(alternate, measured, valid))
                checks.append(row)
                safe &= _passes(row["change"], tolerance/2) and _passes(row["previous_probe_change"], tolerance/2)
                alternate = measured
            extent = dict(response_edited=True, proposal_accepted=bool(safe), proposal_nodes=len(self.azimuth_rad),
                          proposal_checks=checks)
            if safe:
                diagnostics = {**previous, **proposal.diagnostics, **extent, "angular_mode": "continuous",
                               "quadrature_reused": True, "response_positional_evaluations": len(checks)+1}
                return AzimuthResult(proposal.power, None, diagnostics)
            try:
                result = new_plan.average(
                    texture, density_bandwidth=previous["density_bandwidth"], minimum_width_rad=previous["minimum_width_rad"],
                    start_rad=origin, positional_tolerance=tolerance, max_nodes=cap, **common,
                )
            except AzimuthConvergenceError as exc:
                raise AzimuthConvergenceError(str(exc), {**exc.diagnostics, **extent}) from exc
            diagnostics = {**result.diagnostics, **extent, "quadrature_reused": False}
            return AzimuthResult(result.power, result.paths, diagnostics)
        finally:
            new_plan.release()


def _quadrature_identity(prepared):
    p = prepared.plan
    return (p, prepared.region, prepared.backend, p.stack, p.energy_eV, p.k_in, p.k_out,
            p.valid, p.q_lab_Ainv, p.incoming_basis, p.outgoing_basis, p.trial_workspace_bytes, prepared._local,
            prepared._contrast, prepared._terms, prepared._reference)


def _same_quadrature_owner(prepared, identity):
    current = _quadrature_identity(prepared)
    return all(a is b or (type(a) in (int, float) and a == b) for a, b in zip(current, identity, strict=True))


def _scalar(value, name):
    value = real_array(value, name)
    if value.ndim != 0:
        raise ValueError(f"{name} must be scalar")
    return float(value)


def _node_count(value, name, low):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < low:
        raise ValueError(f"{name} must be an integer of at least {low}")
    return int(value)


def _texture_weights(texture, angles):
    raw = real_array(texture(np.remainder(angles, _TAU)) if callable(texture) else texture, "texture")
    if raw.ndim == 0:
        raw = np.full(len(angles), raw)
    if raw.shape != angles.shape or np.any(raw < 0):
        raise ValueError("texture needs a nonnegative density at each angle")
    peak = raw.max()
    if peak == 0:
        return None, None, None
    scaled = raw / peak
    total = scaled.sum()
    weights = scaled / total
    # Raw zeroth moment detects changes hidden by normalization.
    log_mass = np.log(peak) + np.log(total / len(angles))
    moments = weights @ np.exp(1j * angles[:, None] * np.arange(1, 5))
    return weights, log_mass, moments


def _difference(candidate, reference, valid):
    if not valid.any():
        return dict(peak_channel_error=0., worst=None)
    lhs, rhs = candidate[valid], reference[valid]
    if not np.isfinite(lhs).all() or not np.isfinite(rhs).all() or np.any(lhs < 0) or np.any(rhs < 0):
        return dict(peak_channel_error=None, worst=None, failure="nonfinite or negative live power")
    peak = abs(rhs).max(axis=0)
    delta = lhs - rhs
    with np.errstate(over="ignore"):
        error = abs(delta) / np.where(peak > 0, peak, 1.)
    error = np.where((peak == 0) & (delta != 0), np.inf, error)
    where = np.unravel_index(error.argmax(), error.shape)
    ray = np.flatnonzero(valid)[where[0]]
    return dict(peak_channel_error=float(error[where]) if np.isfinite(error[where]) else None,
                worst=[int(ray), *map(int, where[1:])], signed_electron2=float(delta[where]),
                reference_peak_electron2=float(peak[where[1:]]))


def _passes(check, limit):
    error = check["peak_channel_error"]
    return error is not None and error <= limit


def _density_error(current, previous):
    mass, moments = current
    old_mass, old_moments = previous
    return max(float(np.expm1(min(1., abs(mass - old_mass)))), float(abs(moments - old_moments).max()))


def _pilot(prepared, domain, bandwidth, width):
    live = prepared.plan.valid
    span = np.linalg.norm(np.ptp(prepared._local[:, :2], axis=0))
    _, vectors, copies = prepared._domain_geometry(domain)
    with np.errstate(over="ignore", invalid="ignore"):
        span += np.linalg.norm(vectors[:2], axis=0) @ (np.asarray(copies, float) - 1)
        q = np.linalg.norm(prepared.plan.q_lab_Ainv[live, :2], axis=1).max(initial=0.)
        phase = q * span if q else 0.
        required = max(9., 1.2 * phase + 2 * bandwidth + 9., 0. if width is None else 8 * (_TAU / width))
    return phase, required


def _insert_midpoints(nodes):
    if len(nodes) == 1:
        return nodes
    grid = np.empty(2 * len(nodes) - 1)
    grid[::2] = nodes
    grid[1::2] = nodes[:-1] + np.diff(nodes) / 2
    return grid


def _optical_checks(prepared, angles, weights, common, recipe, reference, challenge, valid, tol, total_tol,
                    diagnostics):
    """Change each optical axis with the accepted positional grid frozen."""
    from .azimuth import AzimuthResult

    if prepared._u is None or not valid.any():
        diagnostics["optical_fallback"] = "no optical directions or no live rays"
        return None
    u, v, spins = prepared._u, prepared._v, prepared._spins
    fine_spins = ((3 * spins + 1) // 4) * 2 + 1
    axes = {"base": (u, v, spins), "spin": (u, v, fine_spins),
            "detector_u": (_insert_midpoints(u), v, spins), "detector_v": (u, _insert_midpoints(v), spins)}
    axes["joint"] = (axes["detector_u"][0], axes["detector_v"][1], fine_spins)
    attempts = diagnostics["optical_axes"]
    base = None
    elastic = {} if prepared.region._elastic_terms else dict(
        elastic_terms=dict(prepared._terms), elastic_reference_Ainv=prepared._reference,
    )
    for axis, (uu, vv, mm) in axes.items():
        if axis in ("detector_u", "detector_v") and (len(uu), len(vv)) == (len(u), len(v)):
            attempts[axis] = {"status": "fixed coordinate"}
            continue
        trial = prepared if axis == "base" else prepared.plan.prepare_azimuth(
            prepared.region, optical_u=uu, optical_v=vv, optical_spins=mm, stencil=prepared._stencil,
            coordinates=prepared._coordinates, lattice_cache=prepared.lattice_cache, **elastic,
        )
        try:
            result = trial._run(angles, weights=weights, recipe=recipe, tolerance=tol,
                                audit_reference=reference, **common)
            values = trial.backend.to_host(result.power)
        finally:
            if axis != "base":
                trial.release()
        row = {"execution": result.diagnostics, "same_grid": _difference(values, reference, valid),
               "shifted_direct": _difference(values, challenge, valid)}
        if base is not None:
            row["change_from_base"] = _difference(values, base[1], valid)
        attempts[axis] = row
        if result.diagnostics["fallbacks"].get("lattice cache unavailable", 0):
            diagnostics.setdefault("optical_fallback", f"{axis} lattice cache unavailable")
        elif (result.diagnostics["executed_rays"].get(recipe, 0) != int(valid.sum())
                or not _passes(row["same_grid"], tol / 2)
                or not _passes(row["shifted_direct"], total_tol)):
            diagnostics.setdefault("optical_fallback", f"{axis} optical check failed")
        if axis == "base":
            base = result, values
    diagnostics["checked_recipes"] = {
        axis: row["execution"]["executed_rays"] for axis, row in attempts.items() if "execution" in row
    }
    if "optical_fallback" in diagnostics:
        return None
    for axis, row in attempts.items():
        if "change_from_base" in row and not _passes(row["change_from_base"], tol):
            diagnostics["optical_fallback"] = f"{axis} optical refinement changed the result"
            return None
    result = base[0]
    return AzimuthResult(result.power, result.paths, {**result.diagnostics, **diagnostics, "resolved": True,
                                                      "returned_rays": result.diagnostics["executed_rays"]})


def _average(prepared, texture, *, density_bandwidth, minimum_width_rad, start_rad, positional_tolerance,
             optical_tolerance, initial_nodes, max_nodes, recipe, domain, fields, coherency, analyzer_basis,
             capture=False):
    from .azimuth import AzimuthResult

    ptol = _scalar(positional_tolerance, "positional_tolerance")
    otol = _scalar(optical_tolerance, "optical_tolerance")
    start = _scalar(start_rad, "start_rad") % _TAU
    cap = _node_count(max_nodes, "max_nodes", 3)
    count = None if initial_nodes is None else _node_count(initial_nodes, "initial_nodes", 3)
    width = None if minimum_width_rad is None else _scalar(minimum_width_rad, "minimum_width_rad")
    order = 0 if density_bandwidth is None else _node_count(density_bandwidth, "density_bandwidth", 0)
    if not 0 < ptol < 1 or not 0 < otol < 1:
        raise ValueError("both relative tolerances need to lie between zero and one")
    if width is not None and not 0 < width <= _TAU:
        raise ValueError("minimum_width_rad must be positive and at most 2π")
    if recipe not in ("direct", "sparse", "harmonic", "harmonic_cached", "auto"):
        raise ValueError("unknown azimuth recipe")
    if domain is not None and not isinstance(domain, FiniteDomain):
        raise TypeError("domain must be a FiniteDomain")
    if (fields is None) == (coherency is None):
        raise ValueError("provide exactly one of fields or coherency")
    if count is not None and count > cap:
        raise ValueError("initial_nodes must not exceed max_nodes")
    valid = prepared.plan.valid
    diag = dict(angular_mode="continuous", estimator="staggered full-live-ray empirical",
                requested_recipe=recipe, requested_positional_tolerance=ptol, requested_optical_tolerance=otol,
                max_nodes=cap, start_rad=start, density_bandwidth=None if density_bandwidth is None else order,
                minimum_width_rad=width, live_mask=valid.tolist(), history=[], optical_axes={},
                pixel_integration="not requested", positional_evaluations=0, executed_rays={})
    if callable(texture) and density_bandwidth is None and width is None:
        raise AzimuthConvergenceError("a callable density needs bandwidth or minimum-width metadata", diag)
    if texture is None:
        texture = 1.
    if not callable(texture) and _scalar(texture, "texture") <= 0:
        raise ValueError("a constant texture needs positive mass")
    domain = prepared.region.domain if domain is None else domain
    phase, minimum = _pilot(prepared, domain, order, width)
    diag["phase_span_rad"] = float(phase) if np.isfinite(phase) else None
    diag["estimated_minimum_nodes"] = int(np.ceil(minimum)) if np.isfinite(minimum) else None
    if count is None:
        count = min(cap, int(np.ceil(minimum)) | 1) if minimum < cap else cap
    common = dict(domain=domain, fields=fields, coherency=coherency, analyzer_basis=analyzer_basis)
    previous = None
    consecutive = 0
    while True:
        shift = _SHIFTS[len(diag["history"]) % len(_SHIFTS)]
        angles = start + _TAU * (np.arange(count) + shift) / count
        weights, log_mass, moments = _texture_weights(texture, angles)
        row = {"nodes": count, "fractional_offset": shift}
        diag["history"].append(row)
        if weights is None:
            row["failure"] = "grid sampled zero density"
            consecutive, previous = 0, None
        else:
            direct = prepared.run(angles, weights=weights, **common)
            host = prepared.backend.to_host(direct.power)
            diag["positional_evaluations"] += 1
            diag["executed_rays"]["direct"] = diag["executed_rays"].get("direct", 0) + int(valid.sum())
            row.update(weight_sum=float(weights.sum()), log_mean_density=float(log_mass),
                       density_moments=np.column_stack((moments.real, moments.imag)).tolist(),
                       executed_rays=direct.diagnostics["executed_rays"])
            if previous is not None:
                old_grid, old_w, old_direct, old_host, old_mass, old_moments = previous
                row["power_change"] = _difference(old_host, host, valid)
                row["density_change"] = _density_error((log_mass, moments), (old_mass, old_moments))
                converged = (len(old_grid) >= minimum and _passes(row["power_change"], ptol / 4)
                             and row["density_change"] <= ptol / 4)
                consecutive = consecutive + 1 if converged else 0
                if consecutive >= 3:
                    diag.update(positional_error=row["power_change"], accepted_nodes=len(old_grid),
                                challenge_nodes=count, challenge_offset=shift)
                    if capture:
                        from .polarization import analyzer_reference

                        receipt = {**diag, "resolved": True, "accepted_log_mean_density": old_mass,
                                   "accepted_density_moments": diag["history"][-2]["density_moments"]}
                        return PreparedAzimuthQuadrature(
                            frozen(old_grid), frozen(old_w), frozen(angles), frozen(weights),
                            prepared, _quadrature_identity(prepared),
                            (domain, None if fields is None else frozen(fields),
                             None if coherency is None else frozen(coherency), analyzer_reference(analyzer_basis)),
                            json.dumps(receipt, allow_nan=False),
                        )
                    if recipe in ("sparse", "harmonic", "harmonic_cached"):
                        result = _optical_checks(prepared, old_grid, old_w, common, recipe, old_host, host,
                                                 valid, otol, min(ptol, otol), diag)
                        if result is not None:
                            return result
                    elif recipe == "auto":
                        diag["optical_fallback"] = "automatic sampled selection is unavailable"
                    return AzimuthResult(old_direct.power, None, {**old_direct.diagnostics, **diag, "resolved": True,
                                                                  "returned_rays": old_direct.diagnostics["executed_rays"]})
            previous = angles, weights, direct, host, log_mass, moments
        if count == cap:
            raise AzimuthConvergenceError("positional quadrature is unresolved at max_nodes", diag)
        count = min(cap, int(np.ceil(1.38 * count)) | 1)
