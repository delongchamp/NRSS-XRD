"""Ordered bandwidth and divergence integration on a fixed DWBA detector panel."""

from dataclasses import dataclass, fields as dataclass_fields
import json

import numpy as np

from .backends import resolve_backend
from .conventions import frozen
from .cuda_memory import cuda_allocation_failure
from .detector import DetectorPanel
from .ensemble import probabilities
from .illumination import IlluminationSchedule
from .instrument import DetectorResponse, apply_scan_response
from .layered_scattering import ScatteringRegion, _layered_center_support, layered_panel
from .layers import LayerStack
from .pixel_integral import _pixel_digest, _pixel_panel, _pixel_regions, layered_pixel_integral
from .polarization import analyzer_reference, analyzer_weights
from .propagation import grazing_born_power, straight_attenuation
from .qualification import recipe_scope, stable_digest
from .qualified_recipes import read_workflow_recipe
from .radial_aperture import RadialAperture


@dataclass(frozen=True, slots=True, eq=False)
class PreparedLayeredScan:
    """A fixed panel and preflighted energy-dependent population per illumination node."""

    stack: LayerStack
    illumination: IlluminationSchedule
    panel: DetectorPanel
    members: tuple
    weights: np.ndarray | None
    roi: np.ndarray | None
    analyzer_basis: object
    analyzer_weights: np.ndarray
    pixel_integral: bool
    missing_policy: str
    _geometry: tuple
    _status: tuple
    _center_count: np.ndarray
    _footprint_count: np.ndarray
    propagation: str
    _attenuation: tuple
    _solve_panel: DetectorPanel
    _solve_roi: np.ndarray | None
    _compute_count: np.ndarray
    _planned_support: np.ndarray
    detector_response: DetectorResponse | None
    _dose: object | None
    aperture: RadialAperture | None
    _aperture_nodes: tuple

    @property
    def preflight(self):
        """Return one status and the ordered spectral and geometric support per node."""
        import xarray as xr

        schedule = self.illumination
        shape = schedule.weights.shape
        report = xr.Dataset(
            {
                "node_weight": (("scan", "node"), schedule.weights),
                "expected_live_pixel_centers": (("scan", "node"), self._center_count),
                "node_status": (("scan", "node"), np.asarray(self._status).reshape(shape)),
                "k_in_unit": (("scan", "node", "xyz"), schedule.directions),
            },
            coords={"scan": np.arange(shape[0]), "node": np.arange(shape[1]), "xyz": list("xyz"),
                    "energy_eV": ("scan", schedule.energies.energy_eV, {"units": "eV"}),
                    "calibrated_eV": ("scan", schedule.energies.calibrated_eV, {"units": "eV"}),
                    "node_energy_eV": (("scan", "node"), schedule.nodes_eV, {"units": "eV"})},
        )
        if self.pixel_integral:
            report["expected_live_pixel_footprints"] = (("scan", "node"), self._footprint_count)
        report["expected_computed_pixels"] = (("scan", "node"), self._compute_count)
        return report

    def pixel_recipe_scope(self, *, backend="numpy", device=None, ray_block=256, rtol=1e-6, max_order=33,
                           trial_workspace_bytes=256*2**20):
        """Fingerprint a prepared DWBA pixel scan and its labeled detector outputs."""
        if not self.pixel_integral or self.propagation != "dwba":
            return None
        return self._scan_scope(backend, device, ray_block, rtol, max_order, trial_workspace_bytes,
                                "layered_scan_pixel_integrals")

    def spectral_recipe_scope(self, *, backend="numpy", device=None, ray_block=256, rtol=1e-6, max_order=33,
                              trial_workspace_bytes=256*2**20, energy_block=4, pose_block=4,
                              broadcast_optics=True, tile_order="energy_major"):
        """Fingerprint one exact joint energy/population request and native tile settings."""
        if self.propagation != "dwba" or self.aperture is not None:
            return None
        choices = dict(energy_block=energy_block, pose_block=pose_block,
                       broadcast_optics=broadcast_optics, tile_order=tile_order, pixel_integral=self.pixel_integral)
        return self._scan_scope(backend, device, ray_block, rtol, max_order, trial_workspace_bytes,
                                "layered_spectral_batch", choices)

    def _scan_scope(self, backend, device, ray_block, rtol, max_order, trial_workspace_bytes,
                    observable, settings=None):
        medium = resolve_backend(backend, device)
        light = self.illumination
        beam = light.beam
        geometry = {
            "energies_eV": _pixel_digest(light.energies.energy_eV),
            "calibrated_eV": _pixel_digest(light.energies.calibrated_eV), "nodes_eV": _pixel_digest(light.nodes_eV),
            "directions": _pixel_digest(light.directions), "weights": _pixel_digest(light.weights),
            "beam": _pixel_digest(beam.k_in), "fields": _pixel_digest(beam.fields([0.])),
            "coherencies": _pixel_digest(beam.coherencies),
            "analyzer_basis": _pixel_digest(self.analyzer_basis), "analyzer_weights": _pixel_digest(self.analyzer_weights),
            "panel": _pixel_panel(self.panel, self.roi), "solve_panel": _pixel_panel(self._solve_panel, self._solve_roi),
            "status": self._status, "rtol": float(rtol), "max_order": max_order, "ray_block": ray_block,
            "aperture": None if self.aperture is None else self.aperture.identity(),
        }
        if settings is not None:
            geometry["spectral_settings"] = settings
        geometry = stable_digest(geometry)

        def labeled(value):
            if not hasattr(value, "dims"):
                return _pixel_digest(value)
            return dict(dims=value.dims, values=_pixel_digest(value.values),
                        coords={name: _pixel_digest(value[name].values) for name in value.coords})

        response = stable_digest({
            "layers": [(layer.name, layer.thickness_nm, [
                _pixel_digest(layer.permittivity(energy)) if groups is not None else None
                for energy, groups in zip(light.nodes_eV.ravel(), self.members, strict=True)
            ]) for layer in self.stack.layers],
            "groups": [None if item is None else _pixel_regions(item) for item in self.members],
            "weights": _pixel_digest(self.weights),
            "dose": None if self._dose is None else {
                key: (labeled(self._dose[key]), self._dose[key].attrs.get("units")) for key in self._dose.data_vars
            },
            "detector": None if self.detector_response is None else {
                f.name: labeled(getattr(self.detector_response, f.name)) for f in dataclass_fields(self.detector_response)
            },
        })
        return recipe_scope(medium.name, dict(device=medium.device, precision="complex128", phase_cache=False,
                                             workspace_bytes=trial_workspace_bytes), observable,
                            geometry, response)

    def run(self, *, backend="numpy", device=None, recipe="direct", ray_block=None, rtol=1e-6, max_order=33,
            recipe_registry=None, trial_workspace_bytes=None, energy_block=4, pose_block=4,
            broadcast_optics=True, tile_order="energy_major"):
        """Evaluate native scattering per node and reduce labeled host powers in float64.

        Node-level geometry, analyzer powers and coverage are retained. Fail
        if a contributing physical footprint exceeds a requested quadrature
        cap. A masked optical donor keeps its missing weight. Use the explicit
        spectral_batch recipe to cross energy and independent population blocks
        on a common set of detector rays.
        """
        schedule = self.illumination
        shape = schedule.weights.shape
        fields = schedule.beam.fields([0.])
        n_fields = len(schedule.beam.coherencies) if fields is None else len(fields)
        dims = ("scan", "node", "v", "u")
        if self.propagation != "dwba" and recipe != "direct":
            raise ValueError("Born and straight paths require the direct recipe")
        if recipe_registry is not None and (recipe != "auto" or self.propagation != "dwba"):
            raise ValueError("recipe_registry requires a DWBA scan and recipe='auto'")
        ceilings = {key: value for key, value in (("ray_block", ray_block),
                                                 ("trial_workspace_bytes", trial_workspace_bytes))
                    if value is not None}
        ray_block = 256 if ray_block is None else ray_block
        trial_workspace_bytes = 256*2**20 if trial_workspace_bytes is None else trial_workspace_bytes
        memory_fallback = False
        if recipe == "auto" and recipe_registry is not None and self.aperture is None:
            medium = resolve_backend(backend, device)
            spectral_options = dict(energy_block=energy_block, pose_block=pose_block,
                                    broadcast_optics=broadcast_optics, tile_order=tile_order)
            options = dict(backend=backend, device=device, ray_block=ray_block, rtol=rtol, max_order=max_order,
                           trial_workspace_bytes=trial_workspace_bytes, **spectral_options)
            scope = self.spectral_recipe_scope(**options)
            selection = read_workflow_recipe(recipe_registry, scope, allowed={"spectral_batch"}, default="compact",
                                             medium=medium, tuning={}, cuda_family="ET")
            if selection == "spectral_batch":
                try:
                    return self.run(recipe=selection, **options)
                except Exception as error:
                    if not cuda_allocation_failure(medium, error):
                        raise
                recipe, memory_fallback = ("compact" if self.pixel_integral else "direct"), True
        if recipe == "auto" and self.pixel_integral:
            medium = resolve_backend(backend, device)
            scope = None if recipe_registry is None else self.pixel_recipe_scope(
                backend=backend, device=device, ray_block=ray_block, rtol=rtol, max_order=max_order,
                trial_workspace_bytes=trial_workspace_bytes,
            )
            tuning = {}
            recipe = read_workflow_recipe(recipe_registry, scope, allowed={"compact_batch"}, default="compact",
                                          medium=medium, tuning=tuning, cuda_family="W", cuda_ceilings=ceilings)
            if recipe == "compact_batch" and medium.name == "cupy":
                effective = dict(ray_block=ray_block, trial_workspace_bytes=trial_workspace_bytes) | tuning
                try:
                    return self.run(backend=backend, device=device, recipe=recipe, rtol=rtol, max_order=max_order,
                                    **effective)
                except Exception as error:
                    if not cuda_allocation_failure(medium, error):
                        raise
                recipe = "compact"
                memory_fallback = True
        if recipe == "auto":
            recipe = "direct"
        if type(ray_block) is not int or ray_block < 1:
            raise ValueError("ray_block must be a positive integer")
        reporting_roi = np.ones(self.panel.shape, bool) if self.roi is None else self.roi
        readout = ~self.panel.mask & reporting_roi
        routes = {}
        spectral_trace = None
        if recipe == "spectral_batch":
            from .spectral_batch import run_spectral_scan

            power, integral, angle, q, valid, spectral_trace = run_spectral_scan(
                self, resolve_backend(backend, device), ray_block=ray_block, energy_block=energy_block,
                pose_block=pose_block, workspace_bytes=trial_workspace_bytes, relative=rtol, max_order=max_order,
                broadcast_optics=broadcast_optics, tile_order=tile_order,
            )
            routes["spectral_batch"] = len(spectral_trace)
        else:
            valid = np.zeros((*shape, *self.panel.shape), dtype=bool)
            q = np.full((*valid.shape, 3), np.nan)
            angle = np.full(valid.shape, np.nan)
            power = np.full((*valid.shape, 2, n_fields), np.nan)
            integral = np.full_like(power, np.nan)
            for flat, ((scan, node), groups) in enumerate(zip(np.ndindex(shape), self.members, strict=True)):
                if self._geometry[flat] is not None:
                    q[scan, node] = self._geometry[flat].q_lab_xyz.values[0]
                if groups is None:
                    continue
                energy = schedule.nodes_eV[scan, node]
                beam = schedule.beam_at(scan, node)
                window = self._aperture_nodes[flat]
                node_roi = self._solve_roi
                if window is not None and not self.pixel_integral:
                    node_roi = window.computable_center & (window.accepted_solid_angle_sr > 0)
                kwargs = dict(weights=self.weights, roi=node_roi, analyzer_weights=self.analyzer_weights,
                              analyzer_basis=self.analyzer_basis, backend=backend, device=device, recipe=recipe,
                              ray_block=ray_block, trial_workspace_bytes=trial_workspace_bytes)
                if self.pixel_integral:
                    product = layered_pixel_integral(self.stack, [energy], beam, self._solve_panel, groups,
                                                     propagation=self.propagation, rtol=rtol, max_order=max_order,
                                                     aperture=self.aperture, **kwargs)
                    if np.any(product.pixel_active & ~product.pixel_resolved):
                        loc = np.argwhere((product.pixel_active & ~product.pixel_resolved).values)[0, 1:]
                        reason = product.pixel_exhaustion.values[(0, *loc)]
                        raise ValueError(f"unresolved pixel integral at scan {scan}, node {node}, v/u {loc.tolist()}; {reason}")
                    omega = product.solid_angle_sr.values
                    integral[scan, node] = product.I_pixel_analyzed.values[0]
                    power[scan, node] = integral[scan, node]/np.where(omega > 0, omega, 1.)[..., None, None]
                elif self.propagation == "dwba":
                    product = layered_panel(self.stack, [energy], beam, self._solve_panel, groups, **kwargs)
                    omega = product.solid_angle_sr.values if window is None else window.accepted_solid_angle_sr
                    power[scan, node] = product.I_analyzed.values[0]
                    integral[scan, node] = power[scan, node]*omega[..., None, None]
                else:
                    product = self._geometry[flat]
                    omega = product.solid_angle_sr.values if window is None else window.accepted_solid_angle_sr
                    _, _, allowed = _layered_center_support(product)
                    if node_roi is not None:
                        allowed = allowed & node_roi
                    output = power[scan, node].reshape(-1, 2, n_fields)
                    rays = product.k_out_unit.values.reshape(-1, 3)
                    ids = np.flatnonzero(allowed)
                    native = resolve_backend(backend, device)
                    with native.context():
                        for i in range(0, len(ids), ray_block):
                            pixels = ids[i:i+ray_block]
                            value = grazing_born_power(
                                native, self.stack, energy, beam, rays[pixels], groups, self.weights,
                                self.analyzer_basis, self._attenuation[flat],
                            )
                            output[pixels] = native.to_host(value)
                    integral[scan, node] = power[scan, node]*omega[..., None, None]
                if self.propagation == "dwba" or self.pixel_integral:
                    node_routes = json.loads(product.attrs["provenance_json"])["executed_group_tiles"]
                else:
                    node_routes = {self.propagation: (len(ids)+ray_block-1)//ray_block}
                for method, count in node_routes.items():
                    routes[method] = routes.get(method, 0)+count
                valid[scan, node] = allowed[0] if self.propagation != "dwba" and not self.pixel_integral else product.valid.values[0]
                angle[scan, node] = omega
                q[scan, node] = product.q_lab_xyz.values[0]
        reported = valid & readout
        live = np.broadcast_to(reported[..., None, None], power.shape)
        mean, coverage = schedule.average_intensity(power, valid=live)
        area, _ = schedule.average_intensity(integral, valid=live)
        labels = (*dims, "analyzer", "incident")
        dataset = self.preflight.assign_coords(analyzer=["s", "p"], incident=np.arange(n_fields))
        dataset["q_lab_node_xyz"] = ((*dims, "xyz"), q, {"units": "A^-1"})
        dataset["node_solid_angle_sr"] = (dims, angle, {"units": "sr"})
        dataset["node_valid"] = (dims, reported)
        dataset["node_computed"] = (dims, valid)
        dataset["node_planned_support"] = (dims, self._planned_support)
        if self.aperture is not None:
            for name, unit in (
                ("accepted_solid_angle_sr", "sr"), ("lost_solid_angle_sr", "sr"), ("accepted_fraction", "1"),
                ("relative_area_residual", "1"), ("center_selected", "1"), ("computable_center", "1"),
            ):
                values = [np.zeros(self.panel.shape) if node is None else getattr(node, name)
                          for node in self._aperture_nodes]
                dataset[f"node_aperture_{name}"] = (dims, np.asarray(values).reshape(valid.shape), {"units": unit})
        dataset["detector_active"] = (("v", "u"), ~self.panel.mask)
        dataset["reporting_roi"] = (("v", "u"), reporting_roi)
        dataset["I_node_analyzed"] = (labels, np.where(live, power, np.nan), {"units": "electron^2"})
        dataset["I_node_analyzed_integral"] = (labels, np.where(live, integral, np.nan), {"units": "electron^2 sr"})
        if self.detector_response is not None:
            dataset["I_node_analyzed_integral_computed"] = (labels, integral, {"units": "electron^2 sr"})
        reduced = ("scan", "v", "u", "analyzer", "incident")
        dataset["I_analyzed"] = (reduced, mean, {"units": "electron^2"})
        dataset["I_analyzed_integral"] = (reduced, area, {"units": "electron^2 sr"})
        dataset["I_raw"] = (reduced[:3] + ("incident",), np.einsum("...ae,a->...e", mean, self.analyzer_weights),
                            {"units": "electron^2"})
        dataset["I_integral"] = (reduced[:3] + ("incident",), np.einsum("...ae,a->...e", area, self.analyzer_weights),
                                 {"units": "electron^2 sr"})
        dataset["valid"] = (reduced[:3], coverage[..., 0, 0] > 0)
        dataset["coverage"] = (reduced, coverage)
        dataset.attrs["provenance_json"] = json.dumps(dict(
            schema_version=1, solver=self.propagation, observable="layered_illumination_scan", backend=backend,
            requested_recipe=recipe, missing_policy=self.missing_policy,
            analyzer_basis=self.analyzer_basis.tolist() if isinstance(self.analyzer_basis, np.ndarray) else self.analyzer_basis,
            analyzer_transmission=self.analyzer_weights.tolist(),
            executed_group_tiles=routes, spectral_batch_trace=spectral_trace, pixel_measure="footprint integral" if self.pixel_integral else "center times solid angle",
            population="node-weighted probabilities, absolute valid mass",
            ray_block=ray_block, trial_workspace_bytes=trial_workspace_bytes, cuda_memory_fallback=memory_fallback,
            aperture=None if self.aperture is None else self.aperture.identity(),
        ), sort_keys=True)
        if self._dose is not None:
            for name in self._dose.data_vars:
                if name not in dataset:
                    dataset[name] = self._dose[name].copy(deep=True)
            weighted = (dataset.I_node_analyzed_integral * self._dose.intercepted_weight).sum(
                "node", skipna=True, min_count=1,
            )
            dataset["I_exposure_analyzed_integral"] = weighted.assign_attrs(
                units=f"electron^2 sr {self._dose.intercepted_weight.attrs['units']}",
            )
        if self.detector_response is not None:
            apply_scan_response(dataset, self.detector_response, self._dose)
        return dataset


def prepare_layered_scan(stack, illumination, panel, members, *, weights=None, roi=None,
                         analyzer_basis=None, analyzer_transmission=(1., 1.), pixel_integral=False,
                         missing="raise", propagation="dwba", detector_response=None, dose_options=None, aperture=None):
    """Preflight and freeze a fixed-panel scan across ordered energy and angle nodes.

    Members may be a fixed independent population of ScatteringRegion objects
    (or coherent groups), or a callable of energy returning the same schema.
    A missing-bulk-optics ValueError or a donor callable's KeyError or ValueError
    fails by default. Use missing='mask' to preserve its lost probability.
    Center sampling requires a detector-active, illuminated center in the
    ROI above the horizon. Pixel-integral requests use the clipped physical
    footprint, which may contribute even if its center is below the horizon.
    Select vacuum Born or straight-path coherent attenuation with propagation.
    An optional detector response expands the solve to the needed PSF halo.
    A RadialAperture configures physical selection before detector response.
    Its resolved method requests footprint integration, while its other
    methods weight model center densities.
    Supply keyword arguments for IlluminationSchedule.dose as dose_options.
    """
    if not isinstance(stack, LayerStack) or not isinstance(illumination, IlluminationSchedule) or not isinstance(panel, DetectorPanel):
        raise TypeError("use a LayerStack, IlluminationSchedule and DetectorPanel")
    if missing not in ("raise", "mask") or not isinstance(pixel_integral, (bool, np.bool_)):
        raise ValueError("missing must be raise or mask and pixel_integral must be boolean")
    if aperture is not None:
        if not isinstance(aperture, RadialAperture):
            raise TypeError("aperture must be a RadialAperture")
        if pixel_integral and aperture.method != "resolved":
            raise ValueError("center aperture methods require center density")
        pixel_integral = aperture.method == "resolved"
    if pixel_integral and panel.beamstop_deg != 0:
        raise ValueError("pixel integration requires a zero angular beamstop")
    if roi is not None:
        roi = np.asarray(roi)
        if roi.shape != panel.shape or roi.dtype.kind != "b":
            raise ValueError("roi must be a boolean array with the detector shape")
        roi = frozen(roi)
    if propagation not in ("dwba", "born", "straight"):
        raise ValueError("propagation must be dwba, born or straight")
    if detector_response is not None and not isinstance(detector_response, DetectorResponse):
        raise TypeError("detector_response must be a DetectorResponse")
    dose = None if dose_options is None else illumination.dose(**dose_options)
    if (detector_response is not None and detector_response.counts_per_photon_electron2_sr is not None
            and (dose is None or dose.intercepted_weight.attrs["units"] != "photons")):
        raise ValueError("absolute counts need an incident photon calibration")
    solve_panel, solve_roi = panel, roi
    if detector_response is not None and detector_response.psf is not None:
        target = ~panel.mask if roi is None else ~panel.mask & roi
        solve_roi = frozen(detector_response.source_roi(target))
        solve_panel = DetectorPanel(
            panel.shape, panel.reference_xyz_mm, panel.pitch_mm, reference_pixel=panel.reference_pixel,
            u_hat=panel.u_hat, v_hat=panel.v_hat, beamstop_deg=panel.beamstop_deg,
        )
    basis = analyzer_reference(analyzer_basis)
    transmission = analyzer_weights(analyzer_transmission)
    if weights is not None:
        weights = frozen(weights)
    fixed = None if callable(members) else tuple(members)
    geometry, status, populations, attenuation = [], [], [], []
    aperture_nodes = []
    center_counts = np.zeros(illumination.weights.shape, dtype=int)
    footprint_counts = np.zeros_like(center_counts)
    compute_counts = np.zeros_like(center_counts)
    planned_support = np.zeros((*illumination.weights.shape, *panel.shape), dtype=bool)
    reporting = ~panel.mask if roi is None else ~panel.mask & roi
    names = tuple(layer.name for layer in stack.layers)
    for scan, node in np.ndindex(illumination.weights.shape):
        attenuation.append(None)
        aperture_nodes.append(None)
        if illumination.weights[scan, node] == 0:
            geometry.append(None)
            status.append("zero weight")
            populations.append(None)
            continue
        energy = float(illumination.nodes_eV[scan, node])
        beam = illumination.beam_at(scan, node)
        if beam.k_in[2] >= 0:
            raise ValueError(f"grazing propagation requires downward incidence at scan {scan}, node {node}")
        geo = solve_panel.geometry(beam, [energy], roi=solve_roi)
        geometry.append(geo)
        center_illumination, _, centers = _layered_center_support(geo)
        center_counts[scan, node] = np.count_nonzero(center_illumination & reporting)
        if pixel_integral:
            margin = .5*(abs(panel.u_hat[2])*panel.pitch_mm[0] + abs(panel.v_hat[2])*panel.pitch_mm[1])
            footprint = geo.position_xyz_mm.values[..., 2] + margin > 0
            support = geo.detector_active.values & geo.roi.values & footprint
            footprint_counts[scan, node] = np.count_nonzero(footprint & reporting)
        else:
            support = centers
        if aperture is not None:
            window = aperture.prepare(solve_panel, beam, energy, roi=solve_roi)
            aperture_nodes[-1] = window
            selected = window.accepted_solid_angle_sr > 0
            support = support & selected
        planned_support[scan, node] = support[0]
        compute_counts[scan, node] = np.count_nonzero(support)
        if not compute_counts[scan, node]:
            status.append("geometric support absent")
            populations.append(None)
            continue
        try:
            if propagation == "dwba":
                for layer in stack.layers:
                    layer.permittivity(energy)
            elif propagation == "straight":
                attenuation[-1] = frozen(straight_attenuation(stack, energy))
            rows = tuple(members(energy)) if fixed is None else fixed
        except (KeyError, ValueError) as exc:
            message = f"missing optical donor at scan {scan}, node {node}, {energy:g} eV: {exc}"
            if missing == "raise":
                raise ValueError(message) from exc
            status.append(message)
            populations.append(None)
            continue
        groups = tuple(group if isinstance(group, ScatteringRegion) else tuple(group) for group in rows)
        if not groups:
            raise ValueError(f"empty scattering population at scan {scan}, node {node}")
        mass, _ = probabilities(weights, len(groups))
        active = tuple(group for group, probability in zip(groups, mass, strict=True) if probability > 0)
        if any(isinstance(group, tuple) and not group for group in active):
            raise ValueError(f"empty scattering population at scan {scan}, node {node}")
        flattened = [region for group in active for region in ((group,) if isinstance(group, ScatteringRegion) else group)]
        for region in flattened:
            if not isinstance(region, ScatteringRegion) or region.layer not in names:
                raise ValueError(f"invalid scattering region or layer at scan {scan}, node {node}")
            index = names.index(region.layer)
            xyz, vectors, copies = region._geometry()
            offsets = -vectors[2] * (np.asarray(copies, dtype=float)-1)
            near = -xyz[:, 2].max() + np.minimum(offsets, 0).sum()
            far = -xyz[:, 2].min() + np.maximum(offsets, 0).sum()
            start = stack.interface_depth_A[index-1] if index else -np.inf
            stop = stack.interface_depth_A[index] if index < len(names)-1 else np.inf
            if not np.isfinite([near, far]).all() or near < start or far > stop:
                raise ValueError(f"population exceeds layer {region.layer!r} at scan {scan}, node {node}")
        status.append("resolved donors")
        populations.append(groups)
    return PreparedLayeredScan(stack, illumination, panel, tuple(populations), weights, roi, basis, transmission,
                               pixel_integral, missing, tuple(geometry), tuple(status),
                               frozen(center_counts), frozen(footprint_counts), propagation, tuple(attenuation),
                               solve_panel, solve_roi, frozen(compute_counts), frozen(planned_support),
                               detector_response, dose, aperture, tuple(aperture_nodes))
