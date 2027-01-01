"""Prepared polarization and finite population edits for coherence windows."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .coherence_window import CoherenceDomain
from .conventions import real_array
from .ensemble import probabilities
from .layered_scattering import LayeredScattering, _coherent_regions
from .polarization import analyzer_reference, coherency_matrices
from .qualification import stable_digest
from .sp2_dispatch import array_identity, physical_layered, workflow_call


@dataclass(frozen=True, slots=True, eq=False)
class WindowEditResult:
    """Ordered edit, energy, ray and output-analyzer powers per expected cell."""

    power: object
    diagnostics: dict


class PreparedWindowEdits:
    """A captured finite pose ensemble at each ordered energy.

    Each pose contains independent depth populations. Their probabilities
    remain fixed while replay changes pose masses and incident coherency.
    """

    def __init__(self, plans, populations, *, depth_weights=None, analyzer_basis=None,
                 window_method="path_overlap"):
        started = perf_counter()
        analyzer = analyzer_reference(analyzer_basis)
        self._plans = tuple(plans)
        if not self._plans or not all(isinstance(plan, LayeredScattering) for plan in self._plans):
            raise ValueError("provide LayeredScattering plans in energy order")
        medium = self._plans[0].backend
        first = self._plans[0]
        if any((plan.backend.name, plan.backend.device) != (medium.name, medium.device)
               or not np.array_equal(plan.k_out, first.k_out) for plan in self._plans):
            raise ValueError("all prepared energies need the same backend, device and ordered rays")
        rows = [tuple(tuple(_coherent_regions(depth) for depth in pose) for pose in row) for row in populations]
        if len(rows) != len(self._plans) or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
            raise ValueError("supply a common ordered pose count for every energy")
        paths, signed, scopes, calculated = [], [], [], {}
        xp = medium.xp
        with medium.context():
            for plan, row in zip(self._plans, rows, strict=True):
                poses, signed_poses = [], []
                for pose in row:
                    mass, _ = probabilities(depth_weights, len(pose))
                    if not all(isinstance(region.domain, CoherenceDomain) for group in pose for region in group):
                        raise ValueError("prepared window edits require statistical box regions")
                    depth_scopes = [physical_layered(plan, [group]) for group in pose]
                    scopes.append(dict(depths=depth_scopes, mass=mass.tolist()))
                    key = stable_digest(scopes[-1])
                    if key in calculated:
                        value, signed_depths = calculated[key]
                        poses.append(value)
                        signed_poses.append(signed_depths)
                        continue
                    value = xp.zeros((len(plan.valid), 2, 2, 2), dtype=xp.complex128)
                    signed_depths = []
                    for group, weight in zip(pose, mass, strict=True):
                        moments = plan.window_statistics(group, method=window_method)
                        signed_depths.append(moments.mean_amplitude.reshape(-1, 2, 2))
                        if weight:
                            value += weight*plan._analyzed_window_gram(moments, analyzer)
                    signed_depths = xp.stack(signed_depths)
                    poses.append(value)
                    signed_poses.append(signed_depths)
                    calculated[key] = value, signed_depths
                paths.append(xp.stack(poses))
                signed.append(tuple(signed_poses))
            self._grams = xp.stack(paths)
            self._signed = tuple(signed)
            self._signed_bytes = sum(block.nbytes for _, block in calculated.values())
            medium.synchronize()
        self._count = len(rows[0])
        self._medium = medium
        self._workspace = min(p.trial_workspace_bytes for p in self._plans)
        self.scope = stable_digest(dict(regions=scopes, analyzer=None if analyzer is None
                                       else np.asarray(analyzer).tolist(), method=window_method))
        self.preparation_seconds = perf_counter()-started

    @property
    def resident_bytes(self):
        """Bytes held by the prepared native window arrays."""
        return 0 if self._grams is None else self._grams.nbytes+self._signed_bytes

    def signed_means(self):
        """Read each ordered energy, pose and depth mean Jones matrix."""
        if self._signed is None:
            raise ValueError("released window basis must be rebuilt")
        first = self._signed[0][0]
        count = max(len(pose) for row in self._signed for pose in row)
        result = np.full((len(self._signed), self._count, count, *first.shape[1:]),
                         complex(np.nan, np.nan), dtype=np.complex128)
        cached = {}
        for i, row in enumerate(self._signed):
            for j, pose in enumerate(row):
                key = id(pose)
                if key not in cached:
                    cached[key] = self._medium.to_host(pose)
                result[i, j, :len(pose)] = cached[key]
        return result

    def release(self):
        """Release retained window moments and signed means owned by this prepared object."""
        self._grams = None
        self._signed = None

    def _edit_inputs(self, weights, coherencies, return_host=True):
        return dict(preparation=self.scope, weights=array_identity(weights), coherencies=array_identity(coherencies),
                    return_host=bool(return_host))

    def run(self, weights, coherencies, *, method="auto", return_host=True, recipe_registry=None):
        """Mix independent poses and project one lab coherency per edit."""
        return workflow_call("CEDIT", self._medium, self._workspace,
                             lambda: self._edit_inputs(weights, coherencies, return_host), method, recipe_registry,
                             lambda route: self._run(weights, coherencies, route, return_host))

    def _run(self, weights, coherencies, method, return_host):
        if self._grams is None:
            raise ValueError("released window basis must be rebuilt")
        if method not in ("window_replay", "window_prepared"):
            raise ValueError("unknown prepared window method")
        weights = np.atleast_2d(real_array(weights, "pose masses"))
        if (weights.shape[1] != self._count or not len(weights) or np.any(weights < 0.)
                or np.any(weights.sum(axis=1) <= 0.)):
            raise ValueError("each edit needs nonnegative masses for every pose")
        weights = weights/weights.sum(axis=1, keepdims=True)
        density = []
        for plan in self._plans:
            lab = coherency_matrices(plan.k_in, coherencies)
            if len(lab) != len(weights):
                raise ValueError("provide one laboratory coherency per edit")
            density.append(plan.incoming_basis @ lab @ plan.incoming_basis.T)
        medium = self._medium
        xp = medium.xp
        with medium.context():
            mass, rho = xp.asarray(weights), xp.asarray(np.stack(density))
            if method == "window_replay":
                values = xp.stack([
                    xp.einsum("p,epraji,eij->era", row, self._grams, state, optimize=True)
                    for row, state in zip(mass, rho.swapaxes(0, 1), strict=True)
                ])
            else:
                values = xp.einsum("dp,epraji,edij->dera", mass, self._grams, rho, optimize=True)
            magnitude = float(xp.nanmax(abs(values.real))) if any(np.any(p.valid) for p in self._plans) else 0.
            imag = float(xp.nanmax(abs(values.imag))) if magnitude else 0.
            if imag > 1e-11*magnitude:
                raise ArithmeticError("prepared window edit produced nonreal power")
            output = values.real
            medium.synchronize()
            if return_host:
                output = medium.to_host(output)
        return WindowEditResult(output, dict(executed=method, preparation_seconds=self.preparation_seconds,
                                             resident_bytes=self.resident_bytes, scope=self.scope,
                                             native_axes=["edit", "energy", "ray", "analyzer"],
                                             normalization="per_expected_cell",
                                             imaginary_peak=imag/max(magnitude, 1e-300)))
