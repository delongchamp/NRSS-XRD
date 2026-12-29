"""Construct the SP2 fixed-angle and statistical-window workloads."""

from functools import cached_property
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from NRSS_XRD import (
    CoherenceDomain, ConnectedTermination, FiniteDomain, LayeredScattering, OOPRule, PreparedWindowEdits,
    ScatteringRegion, atomic_f0, layered_chart_powder, layered_depth_powder, layered_pose_paths,
    layered_termination_series,
)
from NRSS_XRD.backends import resolve_backend
from NRSS_XRD.conventions import wavelength_A
from NRSS_XRD.finite_texture import finite_pose_inputs
from NRSS_XRD.qualification import stable_digest
from NRSS_XRD.sp2_dispatch import SP2_ARMS, array_identity, physical_layered, workflow_scope
from NRSS_XRD.terminations import termination_series_inputs
from check_ac_strips import DEPTHS, DEPTH_WEIGHTS, experiment
from check_p3ht_dwba import motif_cell
from check_p3ht_textured import tensor_setup
from qualification_cases import Comparison

ROLES = ("primary", "held_out", "sentinel")
CHART_WEIGHTS = (.6, .4)
WORKSPACE = 192*2**20
POLE_BLOCK = 64
DENSITY = (16., 0., 0.)


def default_cuda_tuning(family):
    settings = {"trial_workspace_bytes": WORKSPACE}
    if family in ("ANGLE", "SPARSE", "JOINT"):
        settings["pole_block"] = POLE_BLOCK
    return settings


def _poles(orders, *, first=None, count=None):
    rule = OOPRule.solid_angle(48., *orders, gamma_shift=.317, spin_shift=.173)
    if count is None:
        return rule
    start = len(rule.poles)-count if first is None else first
    ids = slice(start, start+count)
    if len(rule.poles[ids]) != count:
        raise ValueError("fixed pole subset exceeds the quadrature grid")
    return OOPRule(rule.poles[ids], rule.rotations[ids], rule.spin_rad, rule.node_measure[ids])


def _upper_edge(model, energy_index):
    result = model["apertures"][energy_index][1]
    nv, nu = model["panel"].shape
    inside = result.center_selected.reshape(nv, nu)[:, nu//2]
    fraction = result.accepted_fraction.reshape(nv, nu)[:, nu//2]
    edge = (fraction > 0) & (fraction < 1)
    accepted = np.flatnonzero(inside)
    if not len(accepted):
        raise ValueError("missing upper aperture center")
    if edge[accepted[-1]]:
        chosen = accepted[-1]
    else:
        adjacent = np.pad(edge, 1)
        candidates = np.flatnonzero(inside & (adjacent[:-2] | adjacent[2:]))
        chosen = candidates[-1] if len(candidates) else accepted[-1]
    return int(chosen)*nu+nu//2


class Workload:
    def __init__(self, family, role, packet, description, *, development=False, tuning=None):
        self.family = family
        self.role = role
        self.development = development
        self.description = description
        self.scope_tuning = None
        self.tuning = default_cuda_tuning(family) if tuning is None else tuning
        self.workspace = self.tuning["trial_workspace_bytes"]
        self.power_axes = ["block", "ray", "analyzer", "incident"]
        if family in ("ANGLE", "SPARSE", "JOINT"):
            self._angle(packet)
        else:
            self._window(packet)

    def _angle(self, packet):
        family, role = self.family, self.role
        hkl = int(role != 2)
        pitch = .075 if role == 1 else .172
        slot = [1, 2, 0][role]
        model = experiment(packet, pitch, hkl)
        nv, nu = model["panel"].shape
        if family == "SPARSE" and role != 2:
            pixels = [0, nv*nu//2, nv*nu-1]
        else:
            pixels = [_upper_edge(model, slot)] if role == 1 else [nv*nu//2]
        if self.development:
            pixels = [index+3 for index in pixels if index+3 < nv*nu] + [nv//2*nu+nu//2+nu]
        self.model = model
        self.rays = model["rays"][pixels]
        self.energy = (2476.0, 2477.6, 2478.2)[slot]
        self.fields = model["beam"].fields([0.])
        self.block = self.tuning["pole_block"]
        self.scope_tuning = {"pole_block": self.block}
        self.regions = []
        self.rules = []
        charts = (0, 1) if family == "JOINT" else (hkl,)
        grain, tensors, q0, elastic = tensor_setup(packet, model["crystal"], self.energy)
        if family == "SPARSE" and role == 2:
            is_scalar = np.all(tensors == tensors[:, :1, :1]*np.eye(3), axis=(1, 2))
            tensors = tensors.copy()
            tensors[is_scalar] += np.diag([.125, -.125, 0.])
        for chart in charts:
            self.regions.append(ScatteringRegion.from_crystal(
                "P3HT", grain, tensors, domain=model["domain"], origin_A=[0., 0., -500.],
                rotation=model["charts"][chart], uniform_cell=motif_cell(grain), elastic_terms=elastic,
                elastic_reference_Ainv=q0))
            orders = ((44, 65, 129), (52, 129, 145))[chart] if hkl else (20, 43, 65)
            if self.development:
                rule = _poles((5, 13, 33))
            elif family == "SPARSE":
                first = 3340 if role == 0 else 0 if role == 2 else None
                rule = _poles(orders, first=first, count=(24,23,3)[role])
            else:
                rule = _poles(orders)
            self.rules.append(rule)
        self.coordinates = dict(pixels=pixels, rays=self.rays.tolist(), reflection="020" if hkl else "100",
                                charts=list(charts), panel_mm=pitch, energy_eV=self.energy,
                                poles=[len(rule.poles) for rule in self.rules],
                                spins=[len(rule.spin_rad) for rule in self.rules])
        if family == "SPARSE":
            self.power_axes = ["pole", "spin", "ray", "analyzer", "incident"]
        elif family == "ANGLE":
            self.power_axes = ["depth_then_mixture", "ray", "analyzer", "incident"]

    def _window(self, packet):
        family = self.family
        description = self.description
        case = description["families"][family][ROLES[self.role]]
        hkl = int(case["reflection"] == "020")
        pitch = case["panel_um"]/1000
        model = experiment(packet, pitch, hkl)
        self.model = model
        nv, nu = model["panel"].shape
        offsets = case["offset_rows"] if not self.development else [-3, 1, 3]
        pixels = [(nv//2+dv)*nu+nu//2 for dv in offsets]
        self.rays = model["rays"][pixels]
        self.fields = model["beam"].fields([0.])
        self.energies = np.atleast_1d(case["energy_eV"]).tolist()
        self.depths = np.atleast_1d(case["depth_nm"]).tolist()
        self.depth_weights = {1: [1.], 2: [.4,.6], 3: DEPTH_WEIGHTS}[len(self.depths)]
        self.coordinates = dict(pixels=pixels, rays=self.rays.tolist(), reflection=case["reflection"], panel_mm=pitch,
                                ordered_eV=self.energies, depths_nm=self.depths, case_description=case)
        self.window = None
        if family != "CMIX":
            widths = np.array(case["shape_nm"], dtype=float)
            if self.development:
                widths *= [.83, 1.13, .91]
            envelope = {"CGAU": "gaussian", "CEXP": "exponential"}.get(family, "box")
            self.window = CoherenceDomain(widths, envelope=envelope)
        self.rotation = None
        self.groups = []
        self.factors = None
        self.max_lags = 513
        if family in ("CEDIT", "CMIX"):
            poses = []
            for (beta, gamma, spin), chart in zip(description["poses_beta_gamma_spin_deg"][:case["poses"]],
                                                 description["chart_indices"][:case["poses"]], strict=True):
                spins = Rotation.from_euler("z", [[spin], [gamma]], degrees=True).as_matrix()
                tilt = Rotation.from_euler("y", beta, degrees=True).as_matrix()
                poses.append(spins[0] @ tilt @ spins[1] @ model["charts"][chart])
        else:
            self.rotation = model["charts"][case["chart"]]
            poses = [self.rotation]
        for energy in self.energies:
            grain, contrast, q0, elastic = tensor_setup(packet, model["crystal"], energy)
            if family in ("CBOX", "CGAU", "CEXP"):
                k_in = model["beam"].k_in
                self.q = (self.rays-k_in)*(2*np.pi/wavelength_A(energy))
                ranges = np.linalg.norm(self.q, axis=1)
                correction = sum((atomic_f0(element, ranges)-atomic_f0(element, q0))[:, None]*weights
                                 for element, weights in elastic.items())
                self.factors = (contrast+correction[..., None, None]*np.eye(3))*grain.occupancy[None, :, None, None]
                self.grain = grain
            elif family == "CMIX":
                repeats = np.asarray(case["repeats"])
                origin = -grain.cell_A @ (repeats-1)/2
                options = dict(domain=FiniteDomain(repeats, grain.cell_A, origin_A=origin),
                               uniform_cell=motif_cell(grain), elastic_terms=elastic, elastic_reference_Ainv=q0)
                cuts = _connected(grain)
                self.groups.append(tuple(tuple((ScatteringRegion.from_crystal(
                    "P3HT", cut, contrast, origin_A=[0, 0, -10*self.depths[0]], rotation=pose, **options),)
                    for cut in cuts) for pose in poses))
            else:
                self.groups.append(tuple(tuple((ScatteringRegion.from_crystal(
                    "P3HT", grain, contrast, origin_A=[0, 0, -10*depth], rotation=pose,
                    domain=self.window, window_reference="uniform", elastic_terms=elastic, elastic_reference_Ainv=q0),)
                    for depth in self.depths) for pose in poses))
        if family == "CEDIT":
            i, j = np.arange(len(poses))[None], np.arange(case["edits"])[:, None]
            self.masses = 1+.6*np.cos(2*np.pi*i/len(poses)+.31*j)
            self.masses /= self.masses.sum(axis=1, keepdims=True)
            theta = .13+.17*j[:,0]
            state = np.stack((np.cos(theta), np.exp(.19j*j[:,0])*np.sin(theta)), axis=-1)
            density = .85*state[..., :, None]*state[:, None, :].conj()+.15*np.eye(2)/2
            basis = self.fields[:2].real
            self.coherencies = basis.T @ density @ basis
            self.power_axes = ["edit", "energy_slot", "ray", "analyzer"]
        elif family == "CMIX":
            a = np.array(case["weights_A"])
            self.mixtures = np.stack([a, 1-a], axis=-1)

    def _plans(self, backend, shifted):
        rays = self.rays.copy() if shifted else self.rays
        if shifted:
            rays[:, 1] += .0003
            rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        energies = [self.energy] if self.family in ("ANGLE", "SPARSE", "JOINT") else self.energies
        return tuple(LayeredScattering(self.model["stack"], value, self.model["beam"].k_in, rays,
                                       backend=backend, trial_workspace_bytes=self.workspace) for value in energies)

    @cached_property
    def physical(self):
        plans = self._plans("numpy", False)
        plan = plans[0]
        family = self.family
        if family in ("ANGLE", "SPARSE", "JOINT"):
            mixture = {} if family != "JOINT" else {"chart_weights": list(CHART_WEIGHTS)}
            depths = {} if family == "SPARSE" else dict(depths=DEPTHS, masses=DEPTH_WEIGHTS, density=DENSITY)
            return finite_pose_inputs(plan, self.regions, self.rules, self.fields, None, **depths) | mixture
        if family == "CDWB":
            return plan._window_power_inputs(self.groups[0][0][0], self.fields, None, None, self.max_lags)
        if family == "CMIX":
            return termination_series_inputs(plans, self.groups, self.mixtures, self.fields, None)
        if family == "CEDIT":
            scopes = [dict(depths=[physical_layered(used, [group]) for group in pose], mass=self.depth_weights)
                      for used, row in zip(plans, self.groups, strict=True) for pose in row]
            prep = stable_digest(dict(regions=scopes, analyzer=None, method="path_fast"))
            return dict(preparation=prep, weights=array_identity(self.masses), coherencies=array_identity(self.coherencies),
                        return_host=True)
        return self.window._born_power_inputs(self.grain.cell_A, self.grain.fractional, self.q, self.factors,
                                              plan.k_in, plan.k_out, self.fields, None, self.rotation, "uniform",
                                              1e-11, 1e-13, self.max_lags)

    def prepare(self, backend, shifted=False):
        return PreparedWindowEdits(self._plans(backend, shifted), self.groups, depth_weights=self.depth_weights,
                                   window_method="path_fast")

    def run(self, backend, name, registry=None, shifted=False, *, prepared=None):
        opts = dict(method=name, recipe_registry=registry)
        family = self.family
        if family == "CEDIT":
            request = self.prepare(backend, True) if shifted else prepared
            result = request.run(self.masses, self.coherencies, **opts)
            return result.power, result.diagnostics["executed"], result.diagnostics | {
                "J_sp_mean": request.signed_means()}
        plans = self._plans(backend, shifted)
        plan = plans[0]
        to_host = plan.backend.to_host
        if family == "ANGLE":
            depth, mixed, details = layered_depth_powder(plan, self.regions[0], self.rules[0], DEPTHS, DEPTH_WEIGHTS,
                                                        fields=self.fields, pole_block=self.block, audit_signed=True, **opts)
            power = np.concatenate([depth, mixed[None]], axis=0)
        elif family == "JOINT":
            depth, chart, mixed, details = layered_chart_powder(plan, self.regions, self.rules, DEPTHS, DEPTH_WEIGHTS,
                                                                CHART_WEIGHTS, fields=self.fields, pole_block=self.block,
                                                                audit_signed=True, **opts)
            power = np.concatenate([depth.reshape(-1, *depth.shape[2:]), chart, mixed[None]], axis=0)
        elif family == "SPARSE":
            paths, power, details = layered_pose_paths(plan, self.regions[0], self.rules[0], fields=self.fields,
                                                      pole_block=self.block, **opts)
            details["signed_paths"] = paths
            details["J_sp_mean"] = paths.sum(axis=(-1, -2))
        elif family == "CDWB":
            per_cell, raw, signed, details = plan.window_power(self.groups[0][0][0], fields=self.fields,
                                                              max_lags=self.max_lags, **opts)
            power = np.stack([to_host(per_cell), to_host(raw)])
            details["J_sp_mean"] = to_host(signed)[None]
        elif family == "CMIX":
            components, mixed, details = layered_termination_series(plans, self.groups, self.mixtures,
                                                                    fields=self.fields, audit_signed=True, **opts)
            # Component (energy, pose, cut) blocks precede mixed (weight, energy, pose) blocks.
            shape = components.shape[-3:]
            power = np.concatenate([components.reshape(-1,*shape), mixed.reshape(-1,*shape)])
        else:
            q = self.q if not shifted else (plan.k_out-plan.k_in)*2*np.pi/wavelength_A(self.energies[0])
            cell, raw, signed, details = self.window.born_power(
                self.grain.cell_A, self.grain.fractional, q, self.factors, k_in=plan.k_in, k_out=plan.k_out,
                fields=self.fields, backend=backend, rotation=self.rotation, reference="uniform", max_lags=self.max_lags,
                workspace_bytes=self.workspace, **opts)
            power = np.stack([to_host(cell)] if raw is None else [to_host(cell), to_host(raw)])
            if signed is not None:
                details["J_sp_mean"] = to_host(signed).reshape(1,len(q),3,3)
        return power, details["executed"], details


def _connected(crystal):
    suffixes = ("", "@2", "@3", "@4")
    groups = {suffix or "first": [s for s in crystal.site_ids if (s.endswith(suffix) if suffix else "@" not in s)]
              for suffix in suffixes}
    if set(map(len, groups.values())) != {25}:
        raise ValueError("Dudenko termination must have four ordered whole groups of 25")
    shifts = [[(1,0,0), (0,1,0), (0,1,1), (1,-1,0)], [(1,0,0), (0,1,-1), (0,1,1), (1,-1,1)]]
    return tuple(ConnectedTermination(label, groups, dict(zip(groups, row, strict=True))).apply(crystal)
                 for label, row in zip(("A", "B"), shifts, strict=True))


def comparisons(family, backend, packet, sp2, *, development=False, tuning=None):
    workload_file = Path(sp2)/"plans/window_workloads.json"
    description = json.loads(workload_file.read_bytes())
    workloads = [Workload(family, index, packet, description, development=development, tuning=tuning)
                 for index in range(3)]
    resolved = {f"{family}-{role}": dict(coordinates=item.coordinates, input_arrays=item.physical,
                                         power_axes=item.power_axes)
                for role, item in zip(ROLES, workloads, strict=True)}
    descriptor = dict(family=family, convention="SP2-1", ordered_roles=list(resolved), roles=resolved)
    fingerprint = stable_digest(descriptor)
    medium = resolve_backend(backend)
    names = SP2_ARMS[family]

    def bind(case, label):
        def run(name, registry=None, shifted=False):
            if family == "CEDIT":
                if "prepared" not in cache and not shifted:
                    prepare()
                return case.run(backend, name, registry, shifted, prepared=cache["prepared"])
            return case.run(backend, name, registry, shifted)

        cache = {}
        def prepare():
            cache["prepared"] = case.prepare(backend)
            current = cache["prepared"]._edit_inputs(case.masses, case.coherencies)
            if current != case.physical:
                raise ValueError("prepared window data differs from the frozen physical request")
            return cache["prepared"]

        def reference():
            if "oracle" not in cache:
                setup = case.prepare("numpy") if family == "CEDIT" else None
                cache["oracle"] = case.run("numpy", names[0], prepared=setup)
            return cache["oracle"]

        def amplitude():
            # A stationary bulk power has no finite-window amplitude.
            return 0., {"observable": "stationary bulk power", "family": family}

        dual = family not in ("CGAU", "CEXP")
        has_paths = family in ("ANGLE", "SPARSE", "JOINT", "CMIX")
        context = dict(physical_inputs_sha256=fingerprint, role_sha256=stable_digest(resolved[label]),
                       physical_descriptor=descriptor, role_descriptor=resolved[label])
        scope = workflow_scope(family, medium, case.workspace, case.physical, tuning=case.scope_tuning)
        return Comparison(names, run, lambda: reference()[0], context, scope=scope,
                          automatic=lambda registry, shifted=False: run("auto", registry, shifted),
                          channels=(lambda: reference()[2]["J_sp_mean"]) if dual else None,
                          amplitude_audit=None if dual else amplitude,
                          prepare=prepare if family == "CEDIT" else None,
                          signed_paths=(lambda: reference()[2]["signed_paths"]) if has_paths else None)

    return {label: bind(workload, label) for label, workload in zip(resolved, workloads, strict=True)}
