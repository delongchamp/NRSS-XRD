"""Statistical coherence domains for a periodically repeated motif."""

from dataclasses import asdict, dataclass, replace
from itertools import islice, product
import math
import os
from numbers import Real

import numpy as np

from ._born_planner import Route, Work, choose
from ._born_resources import BornResources, allocation_failure
from .backends import resolve_backend
from .conventions import cell_matrix, complex_expm1, frozen, real_array
from .polarization import outgoing_analyzers, polarization_vectors
from .sp2_dispatch import SP2_ARMS, array_identity, workflow_call, workflow_method
from .texture import Texture


class CoherenceConvergenceError(ArithmeticError):
    """The statistical domain could not be evaluated within its work limit."""

    def __init__(self, message):
        super().__init__(message)


class UnsupportedCoherenceModelError(ValueError):
    """The supplied support does not define the requested physical model."""

    def __init__(self, message):
        super().__init__(message)


BORN_WINDOW_FAMILIES = dict(box="CBOX", gaussian="CGAU", exponential="CEXP")


def born_window_inputs(domain, cell, fractional, q, factors, *, center, rotation, reference, rtol, atol, max_lags):
    return dict(domain=domain.provenance(), cell=array_identity(cell), fractional=array_identity(fractional),
                q=array_identity(q), factors=array_identity(factors), center=array_identity(center),
                rotation=array_identity(rotation), reference=array_identity(reference),
                rtol=rtol, atol=atol, max_lags=max_lags)


@dataclass(frozen=True, slots=True, eq=False, init=False)
class CoherenceDomain:
    """Coherence lengths in nm, with continuous widths and one common phase.

    A box uses full lattice face separations unless width_basis is direct.
    An axis with phase None is uniformly random. A value in [0, 1) fixes it.
    In a smooth bulk correlation, lengths are standard deviations (Gaussian)
    or 1/e lengths (exponential) along columns of an orthonormal crystal frame.
    """

    lengths_nm: tuple[float, float, float]
    lengths_A: np.ndarray
    envelope: str
    width_basis: str
    axes: np.ndarray
    phase: tuple[float | None, float | None, float | None]

    def __init__(self, lengths_nm, *, envelope="box", width_basis="normal", axes=None,
                 phase=(None, None, None)):
        raw = tuple(lengths_nm)
        if len(raw) != 3 or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) for v in raw):
            raise ValueError("lengths_nm must contain three real lengths in nm")
        values = real_array(raw, "lengths_nm")
        with np.errstate(over="ignore"):
            lengths = 10*values
        if (values <= 0).any() or not np.isfinite(lengths).all():
            raise ValueError("lengths_nm must be positive and representable in Å")
        if envelope not in ("box", "gaussian", "exponential"):
            raise ValueError("envelope must be box, gaussian or exponential")
        if width_basis not in ("normal", "direct"):
            raise ValueError("width_basis must be normal or direct")
        registration = tuple(phase)
        if len(registration) != 3 or any(
            v is not None and (isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) or not 0 <= v < 1)
            for v in registration
        ):
            raise ValueError("phase must contain three fractional coordinates in [0, 1) or None")
        if envelope == "box" and axes is not None:
            raise ValueError("box axes follow the lattice; use its cell to specify the frame")
        if envelope != "box" and (width_basis != "normal" or any(v is not None for v in registration)):
            raise ValueError("width_basis and phase apply to a finite box")
        object.__setattr__(self, "lengths_nm", tuple(values.tolist()))
        object.__setattr__(self, "lengths_A", frozen(lengths))
        object.__setattr__(self, "envelope", envelope)
        object.__setattr__(self, "width_basis", width_basis)
        object.__setattr__(self, "axes", Texture.single(axes).rotation)
        object.__setattr__(self, "phase", tuple(None if v is None else float(v) for v in registration))

    def resolve(self, cell_A, *, center_A=(0., 0., 0.), rotation=None):
        """Resolve a lattice-aligned window with its center fixed in the laboratory."""
        if self.envelope != "box":
            raise UnsupportedCoherenceModelError("a bulk correlation needs a separate finite placement model")
        cell = cell_matrix(cell_A)
        center = real_array(center_A, "center_A")
        if center.shape != (3,):
            raise ValueError("center_A must contain three Cartesian coordinates")
        pitch = (1/np.linalg.norm(np.linalg.inv(cell), axis=1) if self.width_basis == "normal"
                 else np.linalg.norm(cell, axis=0))
        direct = Texture.single(rotation).rotation @ cell
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            widths = self.lengths_A/pitch
            cells = float(np.prod(widths))
            volume = cells*abs(np.linalg.det(cell))
            origin = center - (direct @ widths)/2
        if (not np.isfinite(widths).all() or np.any(widths == 0.) or np.any(widths >= 2**52)
                or not 0 < volume < np.inf or not np.isfinite(origin).all()):
            raise ValueError("the resolved coherence window cannot preserve fractional registration")
        return ResolvedCoherenceBox(frozen(direct), frozen(pitch), frozen(widths), frozen(origin),
                                    frozen(center), self.phase, cells, float(volume))

    def provenance(self):
        """Return serializable input metadata in crystal coordinates."""
        return dict(lengths_nm=self.lengths_nm, envelope=self.envelope, width_basis=self.width_basis,
                    crystal_axes=self.axes.tolist(), phase=self.phase)

    def born(self, cell_A, fractional, q_Ainv, factors, *, center_A=(0., 0., 0.), rotation=None,
             reference=None, backend="numpy", device=None, method="auto", rtol=1e-11,
             atol=1e-13, workspace_bytes=64*2**20, max_lags=257, recipe_registry=None):
        """Return the Born amplitude mean and full second moment on the active backend.

        q_Ainv gives ordered laboratory transfers in angular Å⁻¹. Factors
        are scalar or 3 × 3 crystal tensors per site, optionally per ray.
        Include occupancy in the factors. Both box normalizations are
        available. Reference 'uniform' subtracts the coherent bulk density.
        For a periodic Gaussian, auto chooses a certified real or reciprocal
        sum within both the lag limit and live scratch budget. Both retain
        the site factors at each physical q. Bulk moments have no mean
        amplitude or per-window normalization.
        """
        medium = resolve_backend(backend, device)
        physical = lambda: born_window_inputs(self, cell_A, fractional, q_Ainv, factors, center=center_A,
                                              rotation=rotation, reference=reference, rtol=rtol, atol=atol,
                                              max_lags=max_lags)
        return self._window(medium, workspace_bytes, physical, method, recipe_registry,
                            lambda route, source: self._born(
                                cell_A, fractional, q_Ainv, factors, center_A, rotation, reference,
                                medium, route, rtol, atol, workspace_bytes, max_lags,
                                requested=method, source=source))

    def _window(self, medium, workspace, physical, method, registry, execute):
        family = BORN_WINDOW_FAMILIES[self.envelope]
        if self.envelope == "box":
            return workflow_call(family, medium, workspace, physical, method, registry,
                                 lambda route: execute(route, None))
        if method != "auto":
            return execute(method, "explicit")
        baseline, _ = SP2_ARMS[family]
        if registry is not None:
            route = workflow_method(family, medium, workspace, physical, method, registry)
            return execute(route, "explicit-registry" if route != baseline else "registry-baseline")
        if os.getenv("NRSS_XRD_BORN_AUTO") == "0":
            return execute(baseline, "legacy")
        return execute("auto", "portable")

    def _born(self, cell_A, fractional, q_Ainv, factors, center_A, rotation, reference,
              medium, method, rtol, atol, workspace_bytes, max_lags, *,
              requested, source, project=None, resources=None):
        q = real_array(q_Ainv, "q_Ainv")
        if q.ndim != 2 or q.shape[1] != 3 or not len(q):
            raise ValueError("q_Ainv must contain ordered Cartesian q rows")
        u = _fractions(fractional)
        cell = cell_matrix(cell_A)
        pose = Texture.single(rotation).rotation
        _work_options(rtol, atol, workspace_bytes, max_lags)
        if self.envelope != "box":
            if resources is None:
                resources = BornResources(medium)
            shape = np.shape(factors)
            channels = 9 if len(shape) >= 3 else 1
            staging = 64*len(q)*len(u)*channels
            if staging > resources.read().host:
                raise MemoryError("Born factor validation and conversion exceed host headroom")
        x = np.asarray(factors, dtype=np.complex128)
        shape = (len(q), len(u))
        if x.shape in ((len(u),), (len(u), 3, 3)):
            x = np.broadcast_to(x, (len(q), *x.shape))
        if x.shape == shape:
            x = x[..., None]
        elif x.shape == (*shape, 3, 3):
            x = (pose @ x @ pose.T).reshape(*shape, 9)
        else:
            raise ValueError("factors must give scalar or 3 × 3 tensor values for each ordered site")
        if not np.isfinite(x).all():
            raise ValueError("factors must be finite")
        if self.envelope == "box":
            box = self.resolve(cell, center_A=center_A, rotation=pose)
            if method not in ("auto", "box_pair", "box_fast", "box_explicit"):
                raise ValueError("unknown Born box method")
            rate = -1j*(q @ box.direct_A)
            x = x*np.exp(-1j*(q @ box.origin_A))[:, None, None]
            return box_moments(medium, box, u, x[:, None], rate[:, None], reference=reference,
                               method="box_fast" if method == "auto" else method,
                               workspace_bytes=workspace_bytes, max_lags=max_lags)
        return _smooth_moments(medium, self, cell, pose, u, q, x, reference, method,
                               rtol, atol, workspace_bytes, max_lags, resources, requested, source, project)

    def born_power(self, cell_A, fractional, q_Ainv, factors, *, k_in, k_out, fields, analyzer_basis=None,
                   rotation=None, reference=None, backend="numpy", device=None, method="auto",
                   rtol=1e-11, atol=1e-13, workspace_bytes=64*2**20, max_lags=257, recipe_registry=None):
        """Return analyzed powers per cell and, for a box, per window.

        The fixed laboratory fields and outgoing analyzers project the full
        complex moment. Bulk methods and limits follow :meth:`born`. The
        fourth result lists the executed algorithm, numerical bounds and
        any resource fallback.
        """
        medium = resolve_backend(backend, device)
        center = (0., 0., 0.)
        physical = lambda: self._born_power_inputs(cell_A, fractional, q_Ainv, factors, k_in, k_out, fields,
                                                   analyzer_basis, rotation, reference, rtol, atol, max_lags)

        def evaluate(route, source):
            anchors, _ = outgoing_analyzers(k_in, k_out, analyzer_basis, default="surface")
            incident = polarization_vectors(k_in, fields)
            if len(anchors) != len(q_Ainv):
                raise ValueError("outgoing directions must match the ordered q rows")
            resources = None
            if self.envelope != "box":
                resources = BornResources(medium)
                required = 16*len(anchors)*2*len(incident)*9
                if required > resources.read().host:
                    raise MemoryError("Born polarization projection exceeds host headroom")
            project = np.einsum("rai,sj->rasij", anchors, incident).reshape(len(anchors), 2, len(incident), 9)
            moments = self._born(cell_A, fractional, q_Ainv, factors, center, rotation, reference, medium, route,
                                 rtol, atol, workspace_bytes, max_lags,
                                 requested=method, source=source, project=project, resources=resources)
            if self.envelope != "box":
                return moments
            normalized, raw, imaginary = self._project(medium, project, moments)
            return normalized, raw, moments.mean_amplitude, moments.diagnostics | {"imaginary_peak": imaginary}

        return self._window(medium, workspace_bytes, physical, method, recipe_registry, evaluate)

    def _born_power_inputs(self, cell, fractional, q, factors, k_in, k_out, fields, analyzer_basis,
                           rotation, reference, rtol, atol, max_lags):
        return born_window_inputs(self, cell, fractional, q, factors, center=(0., 0., 0.), rotation=rotation,
                                  reference=reference, rtol=rtol, atol=atol, max_lags=max_lags) | dict(
                                      k_in=array_identity(k_in), k_out=array_identity(k_out),
                                      fields=array_identity(fields), analyzer=array_identity(analyzer_basis))

    @staticmethod
    def _project(medium, projection, moments):
        xp = medium.xp
        with medium.context():
            project = xp.asarray(projection)
            if moments.per_cell.shape[1:] == (1, 1):
                project = project[..., [0,4,8]].sum(axis=-1, keepdims=True)
            results = []
            imaginary = 0.
            for moment in (moments.per_cell, moments.per_window):
                if moment is None:
                    results.append(None)
                    continue
                values = xp.einsum("rasu,ruv,rasv->ras", project, moment, project.conj(), optimize=True)
                scale = max(1e-300, float(abs(values.real).max()))
                imaginary = max(imaginary, float(abs(values.imag).max())/scale)
                if imaginary > 1e-11 or float(values.real.min()) < -1e-11*scale:
                    raise CoherenceConvergenceError("invalid analyzed statistical power")
                results.append(xp.maximum(values.real, 0.))
            return *results, imaginary


@dataclass(frozen=True, slots=True, eq=False)
class ResolvedCoherenceBox:
    """Lattice-coordinate widths and a fixed Cartesian support."""

    direct_A: np.ndarray
    pitch_A: np.ndarray
    widths: np.ndarray
    origin_A: np.ndarray
    center_A: np.ndarray
    phase: tuple
    expected_cells: float
    expected_volume_A3: float

    @property
    def vertices_A(self):
        corners = np.asarray(tuple(product((0., 1.), repeat=3)))
        return self.origin_A + (corners*self.widths) @ self.direct_A.T

    def provenance(self):
        return dict(pitch_A=self.pitch_A.tolist(), widths_in_cells=self.widths.tolist(),
                    cell_columns_A=self.direct_A.tolist(), center_A=self.center_A.tolist(),
                    origin_A=self.origin_A.tolist(), phase=self.phase, expected_cells=self.expected_cells,
                    expected_volume_A3=self.expected_volume_A3)


@dataclass(frozen=True, slots=True, eq=False)
class CoherenceMoments:
    """Native complex128 mean and Hermitian second moment with explicit units."""

    mean_amplitude: object
    per_cell: object
    per_window: object | None
    diagnostics: dict


def _fractions(fractional):
    u = real_array(fractional, "fractional")
    if u.ndim != 2 or u.shape[1] != 3 or not len(u) or np.any(abs(u) >= 2**52):
        raise ValueError("fractional must give representable fractional rows in crystal site order")
    return np.remainder(u, 1.)


def _work_options(rtol, atol, workspace, lags):
    if (not np.isfinite([rtol, atol]).all() or rtol <= 0. or atol <= 0.
            or type(workspace) is not int or workspace <= 0 or type(lags) is not int or lags < 1):
        raise ValueError("give positive finite tolerances and positive integer workspace and lag budgets")


def _ratio(xp, z):
    """Mean decaying exponential over a unit interval."""
    safe = xp.where(z == 0., 1., z)
    return xp.where(z == 0., 1., complex_expm1(xp,z)/safe)


def _geometric(xp, rate, count):
    # Keep the fractional phase in the prefactor. Only reduce the integer lag.
    imag = rate.imag - 2*np.pi*xp.rint(rate.imag/(2*np.pi))
    z = rate.real + 1j*imag
    denominator = complex_expm1(xp,z)
    return xp.where(z == 0., count, complex_expm1(xp,count*z)/xp.where(z == 0., 1., denominator))


def _site_series(xp, u, width, selected_phase, evaluated_phase, rate, anchor):
    first = xp.ceil(-u-selected_phase)
    count = xp.ceil(width-u-selected_phase)-first
    grows = rate.real > 0.
    start = xp.where(grows, first+xp.maximum(0., count-1), first)
    coordinate = xp.where(count > 0, u+evaluated_phase+start, anchor)
    return xp.exp(rate*(coordinate-anchor))*_geometric(xp, xp.where(grows, -rate, rate), count)


def _axis_expectation(xp, u, width, phase, rate, anchor):
    if phase is not None:
        return _site_series(xp, u, width, phase, phase, rate, anchor)
    return width*_ratio(xp, xp.where(rate.real > 0., -rate, rate)*width)


def _partial_path_axis(xp, u, v, width, phase, a, b, xa, xb):
    if phase is not None:
        return (_site_series(xp, u, width, phase, phase, a, xa) *
                _site_series(xp, v, width, phase, phase, b, xb))
    u, v = xp.broadcast_arrays(u, v)
    zeros = xp.zeros_like(u)
    cuts = xp.sort(xp.stack((zeros, xp.remainder(-u, 1.), xp.remainder(width-u, 1.),
                             xp.remainder(-v, 1.), xp.remainder(width-v, 1.), zeros+1), axis=-1), axis=-1)
    low, high = cuts[..., :-1], cuts[..., 1:]
    span = high-low
    midpoint = (low+high)/2
    grows = (a+b).real > 0.
    edge = xp.where(grows, high, low)
    lhs = _site_series(xp, u[..., None], width, midpoint, edge, a, xa)
    rhs = _site_series(xp, v[..., None], width, midpoint, edge, b, xb)
    return (span*lhs*rhs*_ratio(xp, xp.where(grows, -(a+b), a+b)*span)).sum(axis=-1)


def _overlap_axis(xp, delta, width, a, b, xa, xb, max_lags, lag_block):
    limit = int(np.ceil(width))
    count = 2*limit+1
    if count > max_lags:
        raise CoherenceConvergenceError(f"box axis needs {count} lag slots, cap is {max_lags}")
    exponent = a+b
    grows = exponent.real > 0.
    decaying = xp.where(grows, -exponent, exponent)

    def integral(d):
        x_lower = xp.maximum(0., d)
        y_lower = xp.maximum(0., -d)
        span = xp.maximum(0., width-abs(d))
        x = xp.where(span > 0., xp.where(grows, width-y_lower, x_lower), xa)
        y = xp.where(span > 0., xp.where(grows, width-x_lower, y_lower), xb)
        integrand = xp.exp(a*(x-xa)+b*(y-xb))
        return span*integrand*_ratio(xp, decaying*span)

    # Exchanging sites reverses all signed lags. Reduce each opposite-lag
    # pair together so the exchange also mirrors the finite-precision sum.
    total = integral(delta)
    paired_block = max(1, lag_block//2)
    for start in range(1, limit+1, paired_block):
        lag = xp.arange(start, min(start+paired_block, limit+1))
        paired = xp.stack((lag, -lag), axis=-1)
        total += integral(delta[..., None, None]+paired).sum(axis=-1).sum(axis=-1)
    return total


def _reference(xp, reference, uniform, mean):
    if reference is None:
        return xp.zeros_like(mean)
    if isinstance(reference, str):
        if reference != "uniform":
            raise ValueError("reference must be uniform or an explicit signed amplitude")
        return -uniform
    value = xp.asarray(reference, dtype=xp.complex128)
    if value.shape != mean.shape or not bool(xp.isfinite(value).all()):
        raise ValueError("reference must give a finite signed amplitude per ray and channel")
    return value


def box_moments(medium, box, fractional, values, rates, *, reference=None, method="path_overlap",
                workspace_bytes=64*2**20, max_lags=257):
    """Integrate signed paths with one shared box registration.

    values has axes ray, path, site, channel. Each path is evaluated at
    its least attenuated vertex. rates has axes ray, path, fractional axis.
    The second moment uses the conjugate of the second channel.
    """
    xp = medium.xp
    requested = method
    if method == "auto":
        method = "path_overlap"
    if method not in ("path_overlap", "path_fast", "box_pair", "box_fast", "box_explicit"):
        raise ValueError("unknown finite overlap method")
    if workspace_bytes < 4096:
        raise CoherenceConvergenceError("window workspace is below the minimum pair tile")
    tile = min(len(fractional), max(1, int(np.sqrt(workspace_bytes/4096))))
    with medium.context():
        u = xp.asarray(_fractions(fractional))
        x = xp.asarray(values, dtype=xp.complex128)
        rates = xp.asarray(rates, dtype=xp.complex128)
        rays, paths, sites, channels = x.shape
        if rates.shape != (rays, paths, 3) or sites != len(u):
            raise ValueError("path anchors, rates and ordered motif factors have inconsistent axes")
        if paths > 1:
            rate_rows = medium.to_host(rates).transpose(1, 0, 2)
            representatives = {}
            for index, row in enumerate(rate_rows):
                key = tuple(row.ravel())
                representatives.setdefault(key, []).append(index)
            if len(representatives) < paths:
                terms = list(representatives.values())
                x = xp.stack([x[:, group].sum(axis=1) for group in terms], axis=1)
                rates = rates[:, [group[0] for group in terms]]
                paths = len(terms)
        anchor = xp.where(rates.real > 0., xp.asarray(box.widths), 0.)
        uniform = xp.ones((rays, paths), dtype=xp.complex128)
        moments = []
        for d, (width, locked) in enumerate(zip(box.widths, box.phase, strict=True)):
            a, edge = rates[..., d], anchor[..., d]
            uniform *= _axis_expectation(xp, None, width, None, a, edge)
            expectation = _axis_expectation(xp, u[:, d], width, locked, a[..., None], edge[..., None])
            moments.append(xp.broadcast_to(expectation, (rays, paths, sites)))
        ideal = xp.einsum("rp,rpsc->rc", uniform, x)
        random_axes = [axis for axis, phase in enumerate(box.phase) if phase is None]
        if isinstance(reference, str) and reference == "uniform" and len(random_axes) == 3:
            # Uniform registration makes each site's expectation the same as the reference.
            mean = ideal
        else:
            mean = xp.einsum("rps,rpsc->rc", moments[0]*moments[1]*moments[2], x)
        fixed = _reference(xp, reference, ideal, mean)
        shifted = mean+fixed
        if method == "box_explicit":
            result = _explicit_box(xp, u, box, x, rates, anchor, fixed, workspace_bytes)
        else:
            result = shifted[..., :, None]*shifted[..., None, :].conj()
            fast = method in ("path_fast", "box_fast")
            for ray in range(rays):
                for p in range(paths):
                    for q in range(p+1 if fast else paths):
                        arm = _path_covariance(xp, box, u, x[ray, p], x[ray, q], rates[ray, p],
                                               rates[ray, q].conj(), anchor[ray, p], anchor[ray, q],
                                               [m[ray, p] for m in moments], [m[ray, q].conj() for m in moments],
                                               tile, fast, max_lags)
                        result[ray] += arm
                        if fast and p != q:
                            result[ray] += arm.T.conj()
        repaired = 0
        if method != "box_explicit" and len(random_axes) == 1:
            size = xp.linalg.norm(result, axis=(-2, -1))
            # If the pair sum cancels below its arithmetic conditioning,
            # integrate the projected amplitude first over the same phase.
            summation = xp.linalg.norm(x, axis=-1).sum(axis=(1, 2))*np.ceil(box.widths).prod()
            small = medium.to_host(size <= 5e-6*summation**2)
            affected = np.flatnonzero(small)
            if len(affected):
                corrected = _single_phase_gram(medium, box, u, x[affected], rates[affected], anchor[affected],
                                               fixed[affected], [m[affected] for m in moments],
                                               random_axes[0], workspace_bytes)
                result[affected] = corrected
                repaired = len(affected)
        diagnostics = box.provenance()
        diagnostics.update(requested=requested, executed=method, pair_tile=tile, paths=paths,
                           normalization="per_expected_cell", precision="complex128",
                           stable_phase_rays=repaired,
                           fixed_reference=reference if isinstance(reference, str) else reference is not None)
        raw = _hermitian_moment(xp, result, diagnostics)
        medium.synchronize()
        return CoherenceMoments(shifted, raw/box.expected_cells, raw, diagnostics)


def _path_covariance(xp, box, u, left, right, a, b, xa, xb, mean_left, mean_right, tile, fast, max_lags):
    arm = xp.zeros((left.shape[-1], right.shape[-1]), dtype=xp.complex128)
    if all(phase is not None for phase in box.phase):
        return arm
    for js in range(0, len(u), tile):
        j = slice(js, js+tile)
        for ks in range(0, len(u), tile):
            k = slice(ks, ks+tile)
            covariance, expectation = 0., 1.
            for d, (width, locked) in enumerate(zip(box.widths, box.phase, strict=True)):
                mean = mean_left[d][j, None]*mean_right[d][None, k]
                v, w = u[j, None, d], u[None, k, d]
                if locked is not None:
                    covariance = covariance*mean
                    expectation = expectation*mean
                    continue
                if fast and width >= 32*np.finfo(float).eps:
                    overlap = _partial_path_axis(xp, v, w, width, None, a[d], b[d], xa[d], xb[d])
                else:
                    overlap = _overlap_axis(xp, v-w, width, a[d], b[d], xa[d], xb[d], max_lags, 8)
                # This recurrence evaluates the centered covariance a
                # coordinate at a time, before combining the site tensors.
                covariance = covariance*overlap + expectation*(overlap-mean)
                expectation = expectation*mean
            arm += left[j].T @ covariance @ right[k].conj()
    return arm


def _single_phase_gram(medium, box, u, x, rates, anchor, fixed, moments, axis, workspace):
    """Integrate one common translation with coherent projection before power."""
    from numpy.polynomial.legendre import leggauss

    xp = medium.xp
    points = medium.to_host(u[:, axis])
    width = box.widths[axis]
    knots = np.unique(np.r_[0.,1.,np.remainder(-points,1.),np.remainder(width-points,1.)])
    low, high = knots[:-1], knots[1:]
    half = (high-low)/2
    mid = (high+low)/2
    weighted = x
    for other, moment in enumerate(moments):
        if other != axis:
            weighted = weighted*moment[..., None]
    rate, edge = rates[..., axis], anchor[..., axis]
    tile = min(len(low), max(1, workspace//max(1, 512*x.shape[0]*x.shape[1]*len(points))))
    previous = None
    for order in (6, 12, 24, 48):
        nodes, weights = leggauss(order)
        result = xp.zeros((len(x), x.shape[-1], x.shape[-1]), dtype=xp.complex128)
        for start in range(0, len(low), tile):
            part = slice(start, start+tile)
            midpoint = xp.asarray(mid[part])[:, None]
            term = _site_series(xp, u[:, axis], width, midpoint, midpoint,
                                rate[..., None, None], edge[..., None, None])
            amplitude = xp.einsum("rpts,rpsc->rptc", term, weighted, optimize=True)
            center = amplitude.sum(axis=1)+fixed[:, None]
            shifts = xp.asarray(half[part,None]*nodes)
            variation = complex_expm1(xp,rate[..., None, None]*shifts)
            values = center[:, :, None]+xp.einsum("rptg,rptc->rtgc", variation, amplitude, optimize=True)
            result += xp.einsum("rtgc,tg,rtgd->rcd", values, xp.asarray(half[part,None]*weights),
                                values.conj(), optimize=True)
        if previous is not None and bool(xp.all(abs(result-previous) <= 1e-13+1e-11*abs(result))):
            return result
        previous = result
    raise CoherenceConvergenceError("single-phase amplitude refinement did not converge")


def _explicit_box(xp, u, box, x, rates, anchor, fixed, workspace):
    """Independent shifted-site quadrature for small exact controls."""
    from numpy.polynomial.legendre import leggauss

    host = np.asarray(u.get() if hasattr(u, "get") else u)
    intervals = []
    for points, width, phase in zip(host.T, box.widths, box.phase, strict=True):
        if phase is None:
            breaks = np.unique(np.r_[0., 1., np.remainder(-points, 1.), np.remainder(width-points, 1.)])
            intervals.append(tuple(zip(breaks[:-1], breaks[1:], strict=True)))
        else:
            intervals.append(((phase, phase),))
    random = sum(p is None for p in box.phase)
    pieces = np.prod([len(row) for row in intervals], dtype=object)
    if pieces*12**random > workspace//64 or np.max(box.widths) > 256:
        raise CoherenceConvergenceError("explicit common-phase interval control exceeds its work budget")
    previous = None
    for order in (8, 12, 20, 32):
        nodes, weights = leggauss(order)
        answer = xp.zeros((len(x), x.shape[-1], x.shape[-1]), dtype=xp.complex128)
        for edges in product(*intervals):
            axes = []
            for (a, b), phase in zip(edges, box.phase, strict=True):
                axes.append([(phase, 1.)] if phase is not None else
                            list(zip((a+b)/2+(b-a)/2*nodes, (b-a)/2*weights, strict=True)))
            for sample in product(*axes):
                phase, mass = map(np.asarray, zip(*sample, strict=True))
                wave = 1.
                for d, width in enumerate(box.widths):
                    z = host[:, d]+phase[d]
                    first = np.ceil(-z).astype(int)
                    last = np.ceil(width-z).astype(int)
                    points = z[:, None]+np.arange(first.min(), last.max())
                    allowed = xp.asarray((points >= 0.) & (points < width))
                    origin = anchor[..., d, None, None]
                    exponent = rates[..., d, None, None]*(xp.where(allowed, xp.asarray(points), origin)-origin)
                    wave = wave*(xp.exp(exponent)*allowed).sum(axis=-1)
                amplitude = xp.einsum("rps,rpsc->rc", wave, x)+fixed
                answer += float(mass.prod())*amplitude[..., :, None]*amplitude[..., None, :].conj()
        if previous is not None and bool(xp.all(abs(answer-previous) <= 1e-13 + 1e-11*abs(answer))):
            return answer
        previous = answer
    raise CoherenceConvergenceError("explicit common-phase intervals did not converge")


def _hermitian_moment(xp, value, diagnostics, *, absolute_floor=0.):
    hermitian = (value + value.swapaxes(-1, -2).conj())/2
    scale = xp.linalg.norm(hermitian, axis=(-2, -1))
    residual = xp.linalg.norm(value-hermitian, axis=(-2, -1))
    limit = xp.maximum(1e-11*xp.maximum(scale, 1e-13), absolute_floor)
    if not bool(xp.isfinite(value).all()) or bool(xp.any(residual > limit)):
        relative = residual/xp.maximum(scale, 1e-13)
        ray = int(relative.argmax())
        raise CoherenceConvergenceError(f"statistical response is not Hermitian at ray {ray} "
                                        f"(absolute {float(residual[ray]):.8g} e², relative {float(relative[ray]):.8g})")
    eigenvalues = xp.linalg.eigvalsh(hermitian)
    if bool(xp.any(eigenvalues[:, 0] < -limit)):
        ray = int((eigenvalues[:, 0]/xp.maximum(scale, 1e-13)).argmin())
        raise CoherenceConvergenceError(f"statistical response is not positive semidefinite at ray {ray} "
                                        f"(eigenvalue {float(eigenvalues[ray, 0]):.8g} e², "
                                        f"Gram scale {float(scale[ray]):.8g} e²)")
    if absolute_floor:
        # The certified lag tail is an absolute norm bound. A negative
        # eigenvalue inside it may come from truncation of a dark mode.
        clipped = (eigenvalues[:, 0] < 0.) & (eigenvalues[:, 0] >= -absolute_floor)
        if bool(clipped.any()):
            e, vectors = xp.linalg.eigh(hermitian[clipped])
            hermitian[clipped] = (vectors*xp.maximum(e, 0.)[:, None, :]) @ vectors.swapaxes(-1, -2).conj()
        diagnostics["psd_corrections_below_floor"] = int(clipped.sum())
    diagnostics.update(max_hermitian_residual_e2=float(residual.max()),
                       min_eigenvalue_e2=float(eigenvalues.min()))
    return hermitian


def _isolated_axis(frame):
    for axis in np.flatnonzero(np.count_nonzero(frame, axis=0) == 1):
        row, = np.flatnonzero(frame[:, axis])
        if np.count_nonzero(frame[row]) == 1:
            columns = [i for i in range(3) if i != axis]
            rows = [i for i in range(3) if i != row]
            return int(axis), abs(frame[row, axis]), columns, frame[np.ix_(rows, columns)]
    return None


def _exponential_axis(xp, delta, pitch, q):
    offset = xp.remainder(delta, 1.)
    rate = -pitch-1j*q
    return -xp.exp(rate*offset)/complex_expm1(xp,rate)-xp.exp(rate.conj()*(1-offset))/complex_expm1(xp,rate.conj())


def _exponential_plane(xp, delta, frame, coordinate, radius, batch):
    # The absolute-value slopes change sign only at the rows' two roots.
    # Sum the infinite inner series exactly and truncate only the outer lags.
    inner, outer = frame.T
    qi, qo = coordinate
    nonzero = np.flatnonzero(inner)
    base = delta[..., 0, None]
    output = xp.zeros(delta.shape[:-1], dtype=xp.complex128)
    for start in range(-radius, radius+1, batch):
        y = delta[..., 1, None]+xp.arange(start, min(start+batch, radius+1))
        fixed = y[..., None]*xp.asarray(outer)
        roots = xp.sort(xp.ceil(-fixed[..., nonzero]/xp.asarray(inner[nonzero])-base[..., None]), axis=-1)
        first, last = roots[..., 0]+base, roots[..., -1]+base
        decay = float(np.abs(inner).sum())
        coefficient = xp.asarray(inner)

        def exponent(point):
            return -abs(point[..., None]*coefficient+fixed).sum(axis=-1)-1j*qi*point

        value = -xp.exp(exponent(first-1))/np.expm1(-decay+1j*qi)
        value -= xp.exp(exponent(last))/np.expm1(-decay-1j*qi)
        if len(nonzero) == 2:
            lo, hi = first, last-1
            zlo, zhi = exponent(lo), exponent(hi)
            length = last-first
            step = (zhi-zlo)/xp.where(length > 1, length-1, 1.)
            forward = step.real <= 0.
            step = xp.where(forward, step, -step)
            value += xp.where(length > 0, xp.exp(xp.where(forward, zlo, zhi))*_geometric(xp, step, length), 0.)
        output += (value*xp.exp(-1j*qo*y)).sum(axis=-1)
    return output


def _tail_log(sigma, radius, gaussian, offset):
    """Log of the conservative remaining cubic shells, including underflow."""
    k = radius + 1
    lower = (k-offset)*sigma
    if gaussian:
        power = -.5*lower*lower
        step = -((k-offset)+.5)*sigma*sigma
    else:
        power, step = -lower, -sigma
    log_shell = math.log(24*k*k+2)
    log_ratio = math.log1p(24*(2*k+1)/(24*k*k+2)) + step
    return math.inf if log_ratio >= 0. else log_shell + power - math.log(-math.expm1(log_ratio))


def _tail_value(log_tail):
    if log_tail > math.log(np.finfo(float).max):
        return None
    # A nonzero series never receives a zero absolute certificate.
    return max(math.ulp(0.), math.exp(log_tail))


def _certified_route(method, algorithm, tail_log, target, cap):
    limit = math.log(target)
    # Find the first certified radius without enumerating every rejected shell.
    lower, upper = -1, 0
    log_tail = tail_log(upper)
    while log_tail > limit and upper < cap:
        lower, upper = upper, min(cap, max(1, 2*upper))
        log_tail = tail_log(upper)
    if log_tail > limit:
        tail = _tail_value(log_tail)
        bound = "nonfinite" if tail is None else f"{tail:.8g} e²"
        return Route(method, algorithm, upper, tail,
                     f"periodic tail {bound} exceeds {target:.8g} e² at lag radius {upper}")
    while upper-lower > 1:
        mid = (lower+upper)//2
        if tail_log(mid) <= limit:
            upper = mid
        else:
            lower = mid
    return Route(method, algorithm, upper, _tail_value(tail_log(upper)))


def _singular_min(frame):
    sigma = float(np.linalg.svd(frame, compute_uv=False)[-1])
    if not math.isfinite(sigma) or sigma <= 0.:
        raise ValueError("unrepresentable bulk correlation frame")
    return sigma


def _smooth_routes(envelope, frame, spectral, power, target, prefactor, isolated, separable, cap):
    base, fast = f"{envelope}_pair", f"{envelope}_fast"
    gaussian = envelope == "gaussian"
    algorithm = "separable" if separable else "direct"
    if isolated:
        algorithm = "finite_plane" if gaussian else "geometric_axis"
    if not power:
        return Route(base, "zero", 0, 0.), Route(fast, "zero", 0, 0.)
    log_power = math.log(power)
    if separable and not gaussian:
        real = Route(base, algorithm, 0, 0.)
    elif isolated and not gaussian:
        _, pitch, _, remaining = isolated
        sigma = _singular_min(remaining)/math.sqrt(2)
        # log(1 + 2/expm1(x)) = log((1+exp(-x))/(1-exp(-x))).
        scale = log_power + sum(math.log1p(math.exp(-v))-math.log(-math.expm1(-v))
                                for v in (pitch, sigma))
        scale += math.log(2.)-math.log(-math.expm1(-sigma))
        real = _certified_route(base, algorithm, lambda r: scale-sigma*r, target, cap)
    else:
        sigma = _singular_min(frame)
        real = _certified_route(base, algorithm,
                                lambda r: log_power+_tail_log(sigma, r, gaussian, 1.), target, cap)
    if gaussian:
        sigma = _singular_min(spectral)
        scale = log_power + math.log(prefactor)
        return real, _certified_route(fast, "reciprocal",
                                      lambda r: scale+_tail_log(sigma, r, True, .5), target, cap)
    return real, Route(fast, algorithm, real.radius, real.tail, real.exclusion)


def _smooth_moments(medium, domain, cell, pose, u, q, x, reference, method, rtol, atol, workspace, max_lags,
                    resources, requested, source, project):
    envelope = domain.envelope
    baseline, faster = f"{envelope}_pair", f"{envelope}_fast"
    if method not in ("auto", baseline, faster):
        raise ValueError(f"unsupported {envelope} method")
    remove_mean = isinstance(reference, str) and reference == "uniform"
    if reference is not None and not remove_mean:
        raise UnsupportedCoherenceModelError("a bulk correlation only supports zero-harmonic subtraction")
    if workspace < 4096:
        raise CoherenceConvergenceError("bulk workspace is below the minimum pair tile")
    if max_lags >= 2**52:
        raise ValueError("bulk lag limit is too large to represent the requested offsets")
    gaussian = envelope == "gaussian"
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        real_frame = (domain.axes.T/domain.lengths_A[:, None]) @ cell
        q_principal = (q @ pose @ domain.axes)*domain.lengths_A
        q_cell = q @ pose @ cell
        prefactor = ((2*np.pi)**1.5 if gaussian else 8)*np.prod(domain.lengths_A)/abs(np.linalg.det(cell))
        spectral = (domain.axes.T*domain.lengths_A[:, None]) @ (2*np.pi*np.linalg.inv(cell).T) if gaussian else None
        # hypot avoids silently converting a small nonzero motif to exact zero.
        amplitude = np.hypot.reduce(np.abs(x), axis=-1).sum(axis=-1)
        peak = float(amplitude.max())
        power = peak*peak
    if (not all(np.isfinite(v).all() for v in (real_frame, q_principal, q_cell))
            or (gaussian and not np.isfinite(spectral).all()) or not 0 < prefactor < math.inf
            or not math.isfinite(power)):
        raise ValueError("unrepresentable bulk correlation scale or geometry")
    target = min(float(atol), float(rtol)*power)
    if not target and peak:
        raise CoherenceConvergenceError("bulk tail target is below representable positive power")
    aligned = ((np.count_nonzero(real_frame, axis=0) == 1).all()
               and (np.count_nonzero(real_frame, axis=1) == 1).all())
    isolated = None if aligned else _isolated_axis(real_frame)
    real, fast = _smooth_routes(envelope, real_frame, spectral, power, target,
                                prefactor, isolated, aligned, max_lags//2)
    if gaussian and fast.algorithm == "reciprocal":
        if np.max(np.abs(q_cell/(2*np.pi)))+fast.radius >= 2**52:
            fast = replace(fast, exclusion="unrepresentable reciprocal order center or radius")
        if method == faster and aligned:
            # The explicit a16 fast label used the Hermitian real algorithm
            # on an aligned cell. The ordinary planner can use either sum.
            fast = replace(real, method=faster)
    automatic = method == "auto"
    prefer_stable = (automatic and gaussian and remove_mean and power
                     and bool(np.any(np.linalg.norm(q_principal, axis=-1) < .1))
                     and bool(prefactor > 1.))
    # An exponential acceleration only changes real-space scheduling. Give
    # CUDA separated kernels both tile choices and keep the generic direct
    # and CPU defaults until there is evidence for them.
    if automatic:
        offered = (real, fast) if gaussian or (medium.name == "cupy" and (aligned or isolated)) else (real,)
    else:
        offered = (fast if method == faster else real,)
    backup = real if source == "explicit-registry" and method == faster else None
    work = Work(len(q), len(u), x.shape[-1], 0 if project is None else project.shape[-2],
                workspace, medium.name == "cupy")

    def admitted(headroom, alternatives):
        return tuple(work.admit(r, headroom.host, headroom.device) for r in alternatives)

    def require(routes):
        selected = choose(routes, stable_reciprocal=prefer_stable)
        if selected is None:
            reason = "; ".join(f"{r.method} ({r.algorithm}): {r.exclusion}" for r in routes)
            if any("memory" in r.exclusion for r in routes):
                raise MemoryError(reason)
            raise CoherenceConvergenceError(reason)
        return selected

    headroom = resources.read()
    routes = admitted(headroom, offered)
    first = require(routes)
    # Fresh headroom also permits a smaller tile or the other certificate.
    live = resources.read()
    routes = admitted(live, offered)
    chosen = require(routes)
    retry = []
    policy_reason = "lower-predicted-work" if len(routes) > 1 else source
    if len(routes) > 1 and sum(r.exclusion is None for r in routes) == 1:
        policy_reason = "only-admitted-route"
    if prefer_stable and chosen.algorithm == "reciprocal" and len(routes) > 1 and routes[0].exclusion is None:
        policy_reason = "stable-zero-order-subtraction"
    if first.method != chosen.method:
        policy_reason = "live-headroom-reselection"

    def evaluate(active):
        diagnostics = dict(requested=requested, selected=chosen.method, executed=active.method,
                           normalization="per_periodic_cell", envelope=envelope, algorithm=active.algorithm,
                           lattice_lag_radius=active.radius, absolute_tail_e2=active.tail,
                           target_tail_e2=target, tile=active.tile, batch=active.batch, axis_batch=active.axis_batch,
                           fixed_reference=reference, precision="complex128",
                           born_policy=dict(policy="portable-born-v1", source=source, reason=policy_reason,
                                            backend=medium.name, device=medium.device, requested=requested,
                                            selected=chosen.method, executed=active.method, algorithm=active.algorithm,
                                            routes=[asdict(r) for r in routes], active=asdict(active),
                                            memory=asdict(live), retry=bool(retry), retry_history=retry))
        moments = _execute_smooth(medium, real_frame, spectral, isolated, gaussian, q_cell, q_principal,
                                  u, x, prefactor, remove_mean, active, diagnostics)
        if project is None:
            return moments
        normalized, raw, imaginary = CoherenceDomain._project(medium, project, moments)
        with medium.context():
            medium.synchronize()
        diagnostics["imaginary_peak"] = imaginary
        return normalized, raw, moments.mean_amplitude, diagnostics

    remaining = tuple(r for r in offered if r.method != chosen.method)
    if backup is not None:
        remaining = (backup,)
    try:
        return evaluate(chosen)
    except (MemoryError, RuntimeError) as error:
        if not remaining or not allocation_failure(medium, error):
            raise
        failure = f"{type(error).__name__}: {str(error)[:200]}"
    # Leave the exception handler before allocating the fallback. Its traceback
    # can own temporaries. Do not empty a shared allocator or change devices.
    previous = live
    live = resources.read()
    if medium.name == "cupy":
        # Keep the backup within the failed route's device envelope. Real
        # pair fallback can reduce its tile without changing the certificate.
        alternatives = tuple(work.admit(r, live.host, min(live.device, chosen.device_bytes)) for r in remaining)
    else:
        alternatives = admitted(live, remaining)
    fallback = choose(alternatives)
    if fallback is None:
        reason = "; ".join(r.exclusion for r in alternatives)
        raise MemoryError(f"Born {chosen.method} allocation failed ({failure}); no admitted fallback: {reason}")
    retry.append(dict(method=chosen.method, algorithm=chosen.algorithm, error=failure, fallback=fallback.method,
                      before=asdict(previous), planned_device_bytes=chosen.device_bytes))
    policy_reason = "allocation-fallback"
    return evaluate(fallback)


def _execute_smooth(medium, frame, spectral, isolated, gaussian, q_cell, q_principal,
                    u, x, prefactor, remove_mean, route, diagnostics):
    xp = medium.xp
    radius, tile, batch = route.radius, route.tile, route.batch
    with medium.context():
        result = xp.zeros((len(x), x.shape[-1], x.shape[-1]), dtype=xp.complex128)
        if route.algorithm != "zero":
            sites = xp.asarray(u)
            states = xp.asarray(x)
        if route.algorithm == "reciprocal":
            for ray, (coordinate, state) in enumerate(zip(q_cell, states, strict=True)):
                origin = np.rint(coordinate/(2*np.pi)).astype(np.int64)
                shell = product(range(-radius, radius+1), repeat=3)
                while block := tuple(islice(shell, tile)):
                    order = np.asarray(block)+origin
                    if remove_mean:
                        order = order[np.any(order, axis=1)]
                    difference = q_principal[ray]-order @ spectral.T
                    weights = xp.asarray(prefactor*np.exp(-.5*(difference**2).sum(axis=-1)))
                    factor = xp.exp(-2j*xp.pi*(xp.asarray(order) @ sites.T)) @ state
                    result[ray] += factor.T @ (weights[:, None]*factor.conj())
        elif route.algorithm != "zero":
            for ray, (coordinate, state) in enumerate(zip(q_cell, states, strict=True)):
                result[ray] = _smooth_real(xp, state, sites, frame, coordinate, radius, tile, gaussian,
                                           route.algorithm == "separable", batch, axis_batch=route.axis_batch, isolated=isolated,
                                           hermitian=route.method.endswith("_fast"))
            if remove_mean:
                if gaussian:
                    transform = prefactor*np.exp(-.5*(q_principal**2).sum(axis=-1))
                else:
                    transform = prefactor/np.prod(1+q_principal**2, axis=-1)
                mean = states.sum(axis=1)
                result -= xp.asarray(transform)[:, None, None]*mean[..., :, None]*mean[..., None, :].conj()
        gram = _hermitian_moment(xp, result, diagnostics, absolute_floor=diagnostics["target_tail_e2"])
        medium.synchronize()
        return CoherenceMoments(None, gram, None, diagnostics)


def _gaussian_axis(xp, base, pitch, q, radius, batch):
    total = xp.zeros(base.shape, dtype=xp.complex128)
    for start in range(-radius, radius+1, batch):
        axis = base[..., None]+xp.arange(start, min(start+batch, radius+1))
        total += xp.exp(-.5*(axis*pitch)**2-1j*axis*q).sum(axis=-1)
    return total


def _smooth_real(xp, state, sites, frame, coordinate, radius, tile, gaussian, separable, batch, *,
                 axis_batch=0, isolated=None, hermitian=False):
    result = xp.zeros((state.shape[-1], state.shape[-1]), dtype=xp.complex128)
    q = xp.asarray(coordinate)
    basis = xp.asarray(frame.T)
    pitches = np.linalg.norm(frame, axis=0)
    for j0 in range(0, len(sites), tile):
        j = slice(j0, j0+tile)
        for k0 in range(j0 if hermitian else 0, len(sites), tile):
            k = slice(k0, k0+tile)
            delta = sites[j, None, :] - sites[None, k, :]
            if separable:
                kernel = 1.
                for dim, pitch in enumerate(pitches):
                    if gaussian:
                        part = _gaussian_axis(xp, delta[..., dim], pitch, q[dim], radius, axis_batch)
                    else:
                        part = _exponential_axis(xp, delta[..., dim], pitch, q[dim])
                    kernel = kernel*part
            elif isolated and gaussian:
                axis, pitch, columns, remaining = isolated
                isolated_term = _gaussian_axis(xp, delta[..., axis], pitch, q[axis], radius, axis_batch)
                plane = xp.zeros(delta.shape[:-1], dtype=xp.complex128)
                plane_delta = delta[..., columns]
                plane_q = q[columns]
                plane_basis = xp.asarray(remaining.T)
                lag_stream = product(range(-radius, radius+1), repeat=2)
                while block := tuple(islice(lag_stream, batch)):
                    lags = plane_delta[..., None, :]+xp.asarray(block)
                    physical = lags @ plane_basis
                    plane += xp.exp(-.5*(physical**2).sum(axis=-1)-1j*(lags @ plane_q)).sum(axis=-1)
                kernel = isolated_term * plane
            elif isolated:
                axis, pitch, columns, remaining = isolated
                kernel = _exponential_axis(xp, delta[..., axis], pitch, q[axis])
                kernel *= _exponential_plane(xp, delta[..., columns], remaining, coordinate[columns], radius, batch)
            else:
                kernel = xp.zeros(delta.shape[:-1], dtype=xp.complex128)
                lag_stream = product(range(-radius, radius+1), repeat=3)
                while block := tuple(islice(lag_stream, batch)):
                    lags = delta[..., None, :]+xp.asarray(block)
                    physical = lags @ basis
                    decay = (-.5*(physical**2).sum(axis=-1) if gaussian else -abs(physical).sum(axis=-1))
                    kernel += xp.exp(decay-1j*(lags @ q)).sum(axis=-1)
            contribution = state[j].T @ kernel @ state[k].conj()
            result += contribution
            if hermitian and j0 != k0:
                result += contribution.T.conj()
    return result
