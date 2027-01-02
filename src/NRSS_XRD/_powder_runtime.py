"""Admission, execution and bounded recovery for continuous Born powder."""

from collections import OrderedDict
from dataclasses import replace
from importlib import import_module
from importlib.util import find_spec
import json
from math import prod
import os
from threading import Lock
from time import perf_counter

import numpy as np
from scipy import fft as cpu_fft

from ._born_resources import BornResources, allocation_failure
from ._identity import array_identity
from ._powder_policy import METHODS, selected_coefficients, work_features
from ._powder_spin import (
    Motif, PowderConvergenceError, Support, cell_spectrum, direct_power, incident_components,
    lattice_spectrum, optical_classes, optical_coefficients, series_power, spectral_power, spin_basis,
)
from .backends import get_backend_info, resolve_backend
from .domains import FiniteDomain


class PowderMemoryError(MemoryError):
    """A complete continuous spin calculation exceeds an active memory allowance."""


class PowderCache:
    """Bounded cache of read-only motif modes, reusable across repeat counts."""

    def __init__(self):
        self._entries = OrderedDict()
        self._lock = Lock()
        self._bytes = 0
        self._domain = None

    def get(self, key):
        with self._lock:
            modes = self._entries.get(key)
            if modes is not None:
                self._entries.move_to_end(key)
            return modes

    def covering(self, key):
        """Reuse compatible cell rows after the lattice changes the tile boundaries."""
        target, width, offset = key
        prefix, end = target[:-2], target[-2] + target[-1]
        cursor = target[-2]
        parts = []
        with self._lock:
            matches = sorted(
                (origin[-2], origin[-2] + origin[-1], cache_key, modes)
                for cache_key, modes in self._entries.items()
                for origin, n, shift in (cache_key,)
                if origin[:-2] == prefix and n == width and shift == offset
                and origin[-2] < end and origin[-2] + origin[-1] > cursor
            )
            for start, stop, cache_key, modes in matches:
                if start > cursor:
                    break
                if stop <= cursor:
                    continue
                upper = min(end, stop)
                parts.append(modes[cursor - start:upper - start])
                self._entries.move_to_end(cache_key)
                cursor = upper
                if cursor == end:
                    return parts
        return ()

    def put(self, key, value, limit):
        if value.nbytes > limit:
            return
        with self._lock:
            previous = self._entries.pop(key, None)
            if previous is not None:
                self._bytes -= previous.nbytes
            while self._bytes + value.nbytes > limit:
                self._bytes -= self._entries.popitem(last=False)[1].nbytes
            if isinstance(value, np.ndarray):
                value.setflags(write=False)
            self._entries[key] = value
            self._bytes += value.nbytes

    def trim(self, limit):
        with self._lock:
            while self._bytes > limit:
                self._bytes -= self._entries.popitem(last=False)[1].nbytes

    def clear(self):
        with self._lock:
            self._entries.clear()
            self._bytes = 0
            self._domain = None

    def changing_domain(self, identity, repeats):
        with self._lock:
            prior = self._domain
            return prior is not None and prior[0] == identity and (prior[1] != repeats or prior[2])

    def remember_domain(self, identity, repeats, varied):
        with self._lock:
            self._domain = identity, repeats, varied


def _geometry_rows(experiment):
    if experiment.panel is not None:
        return prod(experiment.panel.shape)
    grid = experiment.powder_grid
    if grid.rays is not None:
        return len(grid.rays)
    subdivisions = 1 if experiment.aperture is None else 16
    return (len(grid.radial) - 1) * (len(grid.azimuth) - 1) * grid.radial_order * grid.azimuth_order * subdivisions


def check_continuous_request(job):
    """Validate the physical scope and admit host preparation before constructing rays."""
    experiment = job.experiment
    if experiment.observable not in ("fixed_panel", "powder") or experiment.lines is not None:
        raise ValueError("continuous specimen spin requires finite-object Born panel, powder rays or powder bins")
    if experiment.domain is not None and not isinstance(experiment.domain, FiniteDomain):
        raise ValueError("continuous specimen spin requires a finite domain of identical cells")
    if job.backend_options["precision"] != "double":
        raise ValueError("continuous specimen spin requires double precision")
    if job.texture.method in ("fourier_bessel", "split_fft") and experiment.apply_displacements:
        covariance = job.crystal.displacement_A2
        if not np.array_equal(covariance, covariance[:, 0, 0, None, None] * np.eye(3)):
            raise ValueError(f"{job.texture.method} requires isotropic or disabled displacement factors")
    rows = _geometry_rows(experiment) * len(job.Energies)
    required = rows * 1024 + len(job.Energies) * len(job.crystal.positions_A) * 768 + (1 << 20)
    headroom = BornResources(resolve_backend("numpy")).read()
    if required > headroom.host:
        raise PowderMemoryError(f"continuous spin host preparation needs {required} bytes; RAM allowance {headroom.host}")


def _auto_device(device):
    """Treat optional CUDA availability separately from execution errors."""
    if find_spec("cupy") is None:
        return None, "CuPy is not installed"
    try:
        xp = import_module("cupy")
    except ImportError as error:
        return None, f"CuPy import unavailable ({type(error).__name__})"
    try:
        count = xp.cuda.runtime.getDeviceCount()
    except xp.cuda.runtime.CUDARuntimeError as error:
        if error.status in (35, 100, 803, 804):
            return None, f"CUDA unavailable (status {error.status})"
        raise
    if not count:
        return None, "no visible CUDA devices"
    return resolve_backend("cupy", device), None


def _backend_options(plan, request):
    if request != "auto":
        return (plan.backend,), None
    cpu = plan.backend
    work = plan.q_xyz.size // 3 * len(plan.crystal.positions_A) * len(plan.texture.base.rotations)
    if work < 4096 and plan.options["device"] is None:
        return (cpu,), "CPU preferred for small projected work"
    gpu, reason = _auto_device(plan.options["device"])
    return (cpu,) if gpu is None else (gpu, cpu), reason


def _output_budget(plan):
    rows = plan.q_xyz.size // 3
    fields = len(plan.angles_deg) if plan.beam.explicit_fields is None and plan.beam.coherencies is None else (
        len(plan.beam.coherencies) if plan.beam.coherencies is not None else len(plan.beam.explicit_fields))
    geometry = rows * 256 + len(plan.texture.base.rotations) * 128
    optics = (plan.factors.nbytes + sum(x.nbytes for x in plan.frame_factors.values())
              + plan.displacement_A2.nbytes + plan.crystal.positions_A.nbytes) * 4
    output = rows * (96 * fields + 64)
    return {"geometry": geometry, "optics_and_poles": optics, "output_and_masks": output,
            "host_publication": 2 * (geometry + output), "staging": rows * 32 + (1 << 20)}


class _Fourier:
    """One attempt's Fourier plans with bounded lifetime and explicit work areas."""

    def __init__(self, xp):
        self.xp = xp
        self._plans = OrderedDict()
        self.peak_bytes = 0

    def __call__(self, array, transform):
        if self.xp is np:
            return getattr(cpu_fft, transform)(array, axis=-1, workers=1)
        from cupyx.scipy import fft

        array = self.xp.ascontiguousarray(array)
        key = (transform, array.shape, array.dtype.str)
        plan = self._plans.get(key)
        if plan is None:
            if len(self._plans) == 3:
                self._plans.popitem(last=False)
            plan = fft.get_fft_plan(array, axes=-1, value_type="R2C" if transform == "rfft" else "C2C")
            self._plans[key] = plan
        self._plans.move_to_end(key)
        used = sum(p.work_area.mem.size for p in self._plans.values())
        self.peak_bytes = max(self.peak_bytes, used)
        return getattr(fft, transform)(array, axis=-1, plan=plan)

    def clear(self):
        self._plans.clear()


class PowderRuntime:
    """Share immutable optical preparation and solve complete angular tiles."""

    def __init__(self, plan, resources, initial, shrink, budget):
        self.plan, self.resources = plan, resources
        self.backend = resources.medium
        self.xp = self.backend.xp
        self.request = plan.texture
        self.cache = plan._powder_cache
        self.workspace = plan.options["workspace_bytes"]
        self.cache_limit = min(self.workspace // 8, 32 << 20)
        self.cache.trim(self.cache_limit)
        self.rates, self.profile = selected_coefficients(self.backend) if self.request.method == "auto" else (None, "forced")
        self.shrink = shrink
        self.plan_bytes = budget
        self.initial = initial
        self.fft = _Fourier(self.xp)
        self.specimen_basis = spin_basis(self.request.axis)
        self.lab_basis = plan.experiment.specimen_rotation @ self.specimen_basis
        self.device_basis = self.xp.asarray(self.lab_basis)
        fields = incident_components(plan.beam, plan.angles_deg) @ self.lab_basis
        self.fields_shape = fields.shape[:2]
        self.fields = self.xp.asarray(np.ascontiguousarray(fields.reshape(-1, 3)))
        self.reps, self.labels, self.anisotropic = optical_classes(
            plan.factors, plan.frame_factors, plan.f0_model, plan.displacement_A2,
        )
        domain = plan.experiment.domain
        self.vectors = np.eye(3) if domain is None else domain.repeat_vectors_A.T
        self.counts = np.ones(3, dtype=int) if domain is None else np.asarray(domain.repeats)
        self.poles = OrderedDict()
        self.optics = None
        metadata = json.loads(plan.metadata_json)
        self.cache_identity = (
            self.backend.name, self.backend.device, metadata["texture_sha256"], metadata["geometry_sha256"],
            metadata["response_sha256"], tuple(plan.frame_factors),
            array_identity(plan.experiment.specimen_rotation), array_identity(fields),
            plan.experiment.observable,
            array_identity((plan.panel_geometry or plan.powder_geometry).outgoing),
        )
        self.domain_identity = self.cache_identity, array_identity(self.vectors)
        self.repeats = tuple(map(int, self.counts))
        self.domain_series = self.cache.changing_domain(self.domain_identity, self.repeats)
        # A pole's intrinsic angular support is geometric. The lower
        # bound also permits an absolute-tolerance-only request.
        self.tail = max(5e-17, min(1e-13, self.request.rtol * 1e-4 if self.request.rtol else 1e-15))
        self.records = {"tiles": 0, "smallest_tile": None, "largest_tile": 0, "cache_hits": 0, "cache_misses": 0,
                        "max_scratch_bytes": 0, "max_width": 0, "max_refinements": 0,
                        "max_comparison_ratio": 0., "methods": {}, "first_tile": None, "planning": [],
                        "cost_model": self.profile, "numerical_kernels": {}}
        if self.request.method == "auto" and (self.anisotropic or os.getenv("NRSS_XRD_BORN_AUTO") == "0"):
            self.records["cost_model"] = "anisotropic-direct" if self.anisotropic else "disabled-direct"

    def _pole(self, index):
        if index not in self.poles:
            if len(self.poles) == 2:
                self.poles.popitem(last=False)
            base = self.specimen_basis.T @ self.request.base.rotations[index]
            motif = Motif(self.xp, self.plan.crystal.positions_A, self.plan.crystal.occupancy,
                          self.plan.displacement_A2, self.labels, base, self.vectors, self.counts, self.anisotropic)
            self.poles[index] = motif, self.xp.asarray(base)
        self.poles.move_to_end(index)
        return self.poles[index]

    def _response(self, scan, q, outgoing, base):
        xp = self.xp
        if self.optics is None or self.optics[0] != scan:
            tensors = xp.asarray(self.plan.factors[scan, self.reps])
            if tensors.ndim == 1:
                tensors = tensors[:, None, None] * xp.eye(3)
            fixed = xp.zeros_like(tensors)
            for frame, values in self.plan.frame_factors.items():
                basis = self.lab_basis if frame == "lab" else self.specimen_basis
                fixed += xp.asarray(basis.T @ values[scan, self.reps] @ basis)
            f0 = None if self.plan.f0_model is None else tuple(xp.asarray(x[self.reps]) for x in self.plan.f0_model)
            isotropic = None if self.anisotropic else xp.asarray(self.plan.displacement_A2[self.reps, 0, 0])
            self.optics = scan, tensors, fixed, f0, isotropic
        _, tensors, fixed, f0, isotropic = self.optics
        return optical_coefficients(xp, tensors, fixed, base, self.fields, outgoing, q, f0, isotropic)

    def _estimate(self, method, motif, widths):
        n_sites = len(motif.sort)
        groups = motif.group_count
        channels = 2 * prod(self.fields_shape)
        if method == "direct":
            width, fft_work, recurrence = widths, 0, 0
        elif method == "split_fft":
            n_p, n_w, _ = widths
            width, fft_work, recurrence = max(n_p, n_w), 8 * 16 * (2 * n_p * channels + 2 * n_w), 0
        else:
            width, m, axes = widths
            fft_work = 8 * 16 * width * (channels + 2)
            recurrence = max((m + 1) * n_sites, *(int(c) * (a + 1) for c, a in zip(motif.counts, axes, strict=True))) * 100
        spatial = width * (112 + 32 * groups + 128 * channels)
        if self.xp is np and method != "fourier_bessel":
            spatial += width * 56 * n_sites
        return {"rotation_and_projection": spatial, "fft_and_workspace": fft_work, "bessel_work": recurrence,
                "optical_orders": 1024 + 5 * 16 * channels * groups}

    def _tile(self, method, motif, widths, remaining, *, state=None):
        budget = self.plan_bytes
        state = self.resources.read() if state is None else state
        per_ray = self._estimate(method, motif, widths)
        resident = self.fft.peak_bytes + self.cache_limit
        scratch = max(0, self.workspace - resident)
        host = max(0, state.host - budget["host_publication"] - budget["staging"])
        device = host
        if self.xp is not np:
            spent = max(0, self.initial.device_free - state.device_free)
            device = min(state.device, max(0, self.initial.device - spent))
        limit = min(scratch, host, device)
        byte_count = sum(per_ray.values())
        rays = min(remaining, 256, limit // byte_count, max(1, remaining // self.shrink))
        if rays < 1:
            reason = "workspace" if limit == scratch else ("RAM" if limit == host else "VRAM")
            raise PowderMemoryError(
                f"continuous {method} one-ray tile needs {byte_count} bytes; {reason} allowance {limit} "
                f"(host {host}, device {state.device}, workspace {scratch})"
            )
        return rays, per_ray, state

    def _close(self, reference, candidate):
        xp = self.xp
        error = xp.abs(reference - candidate)
        tolerance = self.request.atol + self.request.rtol * xp.maximum(abs(reference), abs(candidate))
        # Zero requests are exact, which avoids using an arbitrary weak-channel floor.
        ratio = xp.max(error / xp.maximum(tolerance, np.finfo(np.float64).tiny))
        valid = xp.isfinite(reference).all() & xp.isfinite(candidate).all()
        if not bool(valid):
            raise PowderConvergenceError("nonfinite continuous spin power")
        return float(ratio)

    def _cell(self, motif, q, response, widths, offset, key):
        n = widths[0]
        key = key, n, offset
        modes = self.cache.get(key)
        if modes is None and self.domain_series:
            parts = self.cache.covering(key)
            if parts:
                modes = parts[0] if len(parts) == 1 else self.xp.concatenate(parts, axis=0)
        if modes is None:
            modes = cell_spectrum(motif, q, response, n, offset, self.fft)
            self.cache.put(key, modes, self.cache_limit)
            self.records["cache_misses"] += 1
        else:
            self.records["cache_hits"] += 1
        return modes

    def _integrate(self, method, motif, q, response, support, cache_key):
        ratio = float("inf")
        previous = None
        lattice_previous = None
        cell_previous = None
        coarse = support.widths(method)
        for step in range(5):
            widths = support.widths(method, step)
            self._ensure_refinement(method, motif, widths, len(q))
            offset = 0. if step == 0 else (0.3713906763541037 + 0.1732050807568877 * (step - 1))
            if method == "direct":
                value = direct_power(motif, q, response, widths, offset)
            elif method == "fourier_bessel":
                value = series_power(motif, q, response, widths, self.fft)
            else:
                cell = self._cell(motif, q, response, widths, offset, cache_key)
                lattice = lattice_spectrum(motif, q, widths[1], -offset, self.fft)
                value = spectral_power(self.xp, cell, lattice, widths[2])
            if previous is not None:
                ratio = self._close(previous, value)
                if method == "split_fft":
                    for independent in (spectral_power(self.xp, cell, lattice_previous, widths[2]),
                                        spectral_power(self.xp, cell_previous, lattice, widths[2])):
                        ratio = max(ratio, self._close(previous, independent))
                if ratio <= 1:
                    if bool(self.xp.any(value < -self.request.atol - self.request.rtol * abs(value))):
                        raise PowderConvergenceError(f"{method} produced negative projected power")
                    return self.xp.maximum(value, 0), widths, step, ratio
            coarse = widths
            previous = value
            if method == "split_fft":
                cell_previous, lattice_previous = cell, lattice
        raise PowderConvergenceError(
            f"{method} did not resolve all projected channels at widths {coarse}; "
            f"largest successive difference/tolerance {ratio:g}"
        )

    def _ensure_refinement(self, method, motif, widths, rays):
        available, _, _ = self._tile(method, motif, widths, rays * self.shrink)
        if available < rays:
            raise _Retile(available)

    def _select_method(self, motif, support, rays, cache_key):
        if self.request.method != "auto":
            return self.request.method
        if self.records["cost_model"] in ("anisotropic-direct", "disabled-direct"):
            return "direct"
        costs = {}
        exclusions = {}
        state = self.resources.read()
        for method in METHODS:
            try:
                count, scratch, _ = self._tile(method, motif, support.widths(method, 1), rays, state=state)
            except PowderMemoryError as error:
                exclusions[method] = str(error)
                continue
            reused = False
            if method == "split_fft":
                n = support.widths(method)[0]
                base_key = (*cache_key, 0, count)
                key = (base_key, n, 0.)
                reused = self.cache.get(key) is not None or bool(self.domain_series and self.cache.covering(key))
            work = work_features(method, support, rays, len(motif.sort), motif.group_count,
                                 2 * prod(self.fields_shape), motif.counts, count, reused=reused)
            rates = self.rates[method]
            predicted = sum(weight * count for weight, count in zip(rates, work, strict=True))
            if method == "split_fft" and self.domain_series and not reused:
                warm = work_features(method, support, rays, len(motif.sort), motif.group_count,
                                     2 * prod(self.fields_shape), motif.counts, count, reused=True)
                # The caller has changed the lattice on compatible geometry.
                # Price one additional cell use when a subsequent tile can retain it.
                n = max(support.widths(method, step)[0] for step in (0, 1))
                if rays * (n//2 + 1) * 64 * prod(self.fields_shape) <= self.cache_limit:
                    predicted = (predicted + sum(w * c for w, c in zip(rates, warm, strict=True))) / 2
            costs[method] = predicted, sum(scratch.values()) * count
        if not costs:
            raise PowderMemoryError("; ".join(exclusions.values()))
        fastest = min(c[0] for c in costs.values())
        comparable = [method for method in METHODS if method in costs and costs[method][0] <= 1.03 * fastest]
        selected = min(comparable, key=lambda method: (costs[method][1], METHODS.index(method)))
        if len(self.records["planning"]) < 32:
            self.records["planning"].append(dict(method=selected, estimated_ms={m: c[0] for m, c in costs.items()},
                                                 estimated_scratch_bytes={m: c[1] for m, c in costs.items()},
                                                 exclusions=exclusions, changing_domain=self.domain_series))
        return selected

    def power(self, q_lab, scan, outgoing, available, indices):
        """Return weighted analyzer powers on the shared explicit-ray boundary."""
        xp = self.xp
        q = xp.ascontiguousarray(q_lab @ self.device_basis)
        analyzer = outgoing @ self.device_basis
        result = xp.zeros((len(q), 2, self.fields_shape[0]), dtype=xp.float64)
        rho = xp.hypot(q[:, 0], q[:, 1])
        rho_max = float(rho.max())
        support_identity = array_identity(indices)
        for index in available:
            motif, base = self._pole(index)
            support = Support.estimate(rho_max, motif.radius, motif.axes_radius, self.tail)
            cache_prefix = self.cache_identity, support_identity, scan, int(index)
            method = self._select_method(motif, support, len(q), cache_prefix)
            start = 0
            remaining_cap = len(q)
            while start < len(q):
                count, scratch, state = self._tile(method, motif, support.widths(method, 1), min(len(q) - start, remaining_cap))
                part = slice(start, start + count)
                q_part = q[part]
                response = self._response(scan, q_part, analyzer[part], base)
                cache_key = (*cache_prefix, start, count)
                try:
                    powers, widths, level, ratio = self._integrate(method, motif, q_part, response, support, cache_key)
                except _Retile as error:
                    remaining_cap = max(1, error.count)
                    continue
                result[part] += self.request.base.weights[index] * powers.reshape(
                    count, 2, *self.fields_shape,
                ).sum(axis=-1)
                self._record(method, motif, widths, level, ratio, count, scratch, state)
                start += count
        return result

    def _record(self, method, motif, widths, level, ratio, count, scratch, state):
        records = self.records
        records["tiles"] += 1
        records["methods"][method] = records["methods"].get(method, 0) + 1
        kernel = ("cuda-miller" if self.xp is not np else "numpy-miller") if method == "fourier_bessel" else motif.sample_kernel
        records["numerical_kernels"][kernel] = records["numerical_kernels"].get(kernel, 0) + 1
        records["max_width"] = max(records["max_width"], widths if method == "direct" else max(widths[:2]))
        records["max_refinements"] = max(records["max_refinements"], level)
        records["max_comparison_ratio"] = max(records["max_comparison_ratio"], ratio)
        records["smallest_tile"] = min(count, records["smallest_tile"] or count)
        records["largest_tile"] = max(count, records["largest_tile"])
        records["max_scratch_bytes"] = max(records["max_scratch_bytes"], sum(scratch.values()) * count)
        if records["first_tile"] is None:
            records["first_tile"] = {"method": method, "widths": widths, "rays": count,
                                     "per_ray_bytes": scratch, "headroom": {"RAM": state.host, "VRAM": state.device}}


class _Retile(Exception):
    def __init__(self, count):
        self.count = count


def _attempt(plan, backend, resources, shrink, budget, publish, attempts):
    from .panel_solve import run_panel
    from .powder import run_powder

    runtime = None
    record = {"backend": backend.name, "tile_shrink": shrink}
    attempts.append(record)
    try:
        initial = resources.read()
        host_needed = budget["staging"] + budget["host_publication"] + budget["output_and_masks"] + budget["optics_and_poles"]
        native_needed = budget["geometry"] + budget["output_and_masks"] + budget["optics_and_poles"]
        if host_needed > initial.host:
            raise PowderMemoryError(f"continuous spin output and staging need {host_needed} bytes; RAM allowance {initial.host}")
        if backend.name == "cupy" and native_needed > initial.device:
            raise PowderMemoryError(f"continuous spin resident inputs and outputs need {native_needed} bytes; VRAM allowance {initial.device}")
        with backend.context():
            runtime = PowderRuntime(plan, resources, initial, shrink, budget)
            captured = replace(plan, backend=backend, _powder_runtime=runtime)
            result = run_panel(captured) if plan.panel_geometry is not None else run_powder(captured)
            backend.synchronize()
            publication_started = perf_counter()
            if publish and budget["host_publication"] > resources.read().host:
                raise PowderMemoryError("RAM allowance became insufficient for continuous spin xarray publication")
            output = result.to_xarray() if publish else result
            record["status"] = "completed"
            metadata = result.provenance
            metadata["backend"] = get_backend_info(backend.name, device=backend.device)
            diagnostics = metadata["powder_2d"]
            diagnostics.update(runtime.records, attempts=attempts, resident_estimate_bytes=budget,
                               peak_fft_plan_bytes=runtime.fft.peak_bytes,
                               executed_backend=backend.name, selected_methods=sorted(runtime.records["methods"]))
            if publish:
                metadata["timings_s"]["host_dataset"] = perf_counter() - publication_started
            provenance = json.dumps(metadata, sort_keys=True)
            result = replace(result, _metadata_json=provenance)
            if publish:
                output.attrs["provenance_json"] = provenance
            else:
                output = result
            runtime.cache.remember_domain(runtime.domain_identity, runtime.repeats, runtime.domain_series)
        return (result, output), False
    except Exception as error:
        is_cufft_allocation = type(error).__module__ == "cupy.cuda.cufft" and getattr(error, "result", None) == 2
        if not allocation_failure(backend, error) and not is_cufft_allocation:
            raise
        record.update(status="memory", reason=str(error), error=type(error).__name__)
        return None, not isinstance(error, PowderMemoryError)
    finally:
        if runtime is not None:
            runtime.fft.clear()


def run_continuous(plan, *, publish=False):
    """Execute from captured host inputs with bounded memory retries."""
    requested = json.loads(plan.metadata_json)["powder_2d"]["requested_backend"]
    candidates, unavailable = _backend_options(plan, requested)
    attempts = [] if unavailable is None else [{"backend": "cupy", "status": "excluded", "reason": unavailable}]
    budget = _output_budget(plan)
    for backend in candidates:
        resources = BornResources(backend)
        result, retry = _attempt(plan, backend, resources, 1, budget, publish, attempts)
        if result is not None:
            return result
        plan._powder_cache.clear()
        if retry:
            result, _ = _attempt(plan, backend, resources, 2, budget, publish, attempts)
            if result is not None:
                return result
            plan._powder_cache.clear()
    details = "; ".join(f"{attempt['backend']} {attempt['reason']}" for attempt in attempts)
    raise PowderMemoryError(details)
