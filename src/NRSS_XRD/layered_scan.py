"""Ordered bandwidth and divergence integration on a fixed DWBA detector panel."""

from dataclasses import dataclass
import json

import numpy as np

from .conventions import frozen
from .detector import DetectorPanel
from .ensemble import probabilities
from .illumination import IlluminationSchedule
from .layered_scattering import ScatteringRegion, _layered_center_support, layered_panel
from .layers import LayerStack
from .pixel_integral import layered_pixel_integral
from .polarization import analyzer_reference, analyzer_weights


@dataclass(frozen=True, slots=True, eq=False)
class PreparedLayeredScan:
    """A fixed panel and preflighted energy-dependent DWBA population per illumination node."""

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
        return report

    def run(self, *, backend="numpy", device=None, recipe="direct", ray_block=256, rtol=1e-6, max_order=33):
        """Evaluate native scattering per node and reduce labeled host powers in float64.

        Node-level geometry, analyzer powers and coverage are retained. Fail
        if a contributing physical footprint exceeds a requested quadrature
        cap. A masked optical donor keeps its missing weight.
        """
        schedule = self.illumination
        shape = schedule.weights.shape
        fields = schedule.beam.fields([0.])
        n_fields = len(schedule.beam.coherencies) if fields is None else len(fields)
        dims = ("scan", "node", "v", "u")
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
            kwargs = dict(weights=self.weights, roi=self.roi, analyzer_weights=self.analyzer_weights,
                          analyzer_basis=self.analyzer_basis, backend=backend, device=device, recipe=recipe,
                          ray_block=ray_block)
            if self.pixel_integral:
                product = layered_pixel_integral(self.stack, [energy], beam, self.panel, groups,
                                                 rtol=rtol, max_order=max_order, **kwargs)
                if np.any(product.pixel_active & ~product.pixel_resolved):
                    loc = np.argwhere((product.pixel_active & ~product.pixel_resolved).values)[0, 1:]
                    raise ValueError(f"unresolved pixel integral at scan {scan}, node {node}, v/u {loc.tolist()}")
                omega = product.solid_angle_sr.values
                integral[scan, node] = product.I_pixel_analyzed.values[0]
                power[scan, node] = integral[scan, node]/np.where(omega > 0, omega, 1.)[..., None, None]
            else:
                product = layered_panel(self.stack, [energy], beam, self.panel, groups, **kwargs)
                omega = product.solid_angle_sr.values
                power[scan, node] = product.I_analyzed.values[0]
                integral[scan, node] = power[scan, node]*omega[..., None, None]
            valid[scan, node] = product.valid.values[0]
            angle[scan, node] = omega
            q[scan, node] = product.q_lab_xyz.values[0]
        live = np.broadcast_to(valid[..., None, None], power.shape)
        mean, coverage = schedule.average_intensity(power, valid=live)
        area, _ = schedule.average_intensity(integral, valid=live)
        labels = (*dims, "analyzer", "incident")
        dataset = self.preflight.assign_coords(analyzer=["s", "p"], incident=np.arange(n_fields))
        dataset["q_lab_node_xyz"] = ((*dims, "xyz"), q, {"units": "A^-1"})
        dataset["node_solid_angle_sr"] = (dims, angle, {"units": "sr"})
        dataset["node_valid"] = (dims, valid)
        dataset["I_node_analyzed"] = (labels, power, {"units": "electron^2"})
        dataset["I_node_analyzed_integral"] = (labels, integral, {"units": "electron^2 sr"})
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
            schema_version=1, solver="dwba", observable="layered_illumination_scan", backend=backend,
            requested_recipe=recipe, missing_policy=self.missing_policy,
            analyzer_basis=self.analyzer_basis.tolist() if isinstance(self.analyzer_basis, np.ndarray) else self.analyzer_basis,
            analyzer_transmission=self.analyzer_weights.tolist(),
            pixel_measure="footprint integral" if self.pixel_integral else "center times solid angle",
            population="node-weighted probabilities, absolute valid mass",
        ), sort_keys=True)
        return dataset


def prepare_layered_scan(stack, illumination, panel, members, *, weights=None, roi=None,
                         analyzer_basis=None, analyzer_transmission=(1., 1.), pixel_integral=False,
                         missing="raise"):
    """Preflight and freeze a fixed-panel DWBA scan across ordered energy and angle nodes.

    Members may be a fixed independent population of ScatteringRegion objects
    (or coherent groups), or a callable of energy returning the same schema.
    A missing-bulk-optics ValueError or a donor callable's KeyError or ValueError
    fails by default. Use missing='mask' to preserve its lost probability.
    Center sampling requires a detector-active, illuminated center in the
    ROI above the horizon. Pixel-integral requests use the clipped physical
    footprint, which may contribute even if its center is below the horizon.
    """
    if not isinstance(stack, LayerStack) or not isinstance(illumination, IlluminationSchedule) or not isinstance(panel, DetectorPanel):
        raise TypeError("use a LayerStack, IlluminationSchedule and DetectorPanel")
    if missing not in ("raise", "mask") or not isinstance(pixel_integral, (bool, np.bool_)):
        raise ValueError("missing must be raise or mask and pixel_integral must be boolean")
    if pixel_integral and panel.beamstop_deg != 0:
        raise ValueError("pixel integration requires a zero angular beamstop")
    if roi is not None:
        roi = np.asarray(roi)
        if roi.shape != panel.shape or roi.dtype.kind != "b":
            raise ValueError("roi must be a boolean array with the detector shape")
        roi = frozen(roi)
    basis = analyzer_reference(analyzer_basis)
    transmission = analyzer_weights(analyzer_transmission)
    if weights is not None:
        weights = frozen(weights)
    fixed = None if callable(members) else tuple(members)
    geometry, status, populations = [], [], []
    center_counts = np.zeros(illumination.weights.shape, dtype=int)
    footprint_counts = np.zeros_like(center_counts)
    names = tuple(layer.name for layer in stack.layers)
    for scan, node in np.ndindex(illumination.weights.shape):
        if illumination.weights[scan, node] == 0:
            geometry.append(None)
            status.append("zero weight")
            populations.append(None)
            continue
        energy = float(illumination.nodes_eV[scan, node])
        beam = illumination.beam_at(scan, node)
        if beam.k_in[2] >= 0:
            raise ValueError(f"DWBA requires downward incidence at scan {scan}, node {node}")
        geo = panel.geometry(beam, [energy], roi=roi)
        geometry.append(geo)
        _, _, centers = _layered_center_support(geo)
        center_counts[scan, node] = np.count_nonzero(centers)
        if pixel_integral:
            margin = .5*(abs(panel.u_hat[2])*panel.pitch_mm[0] + abs(panel.v_hat[2])*panel.pitch_mm[1])
            support = (geo.detector_active.values & geo.roi.values
                       & (geo.position_xyz_mm.values[..., 2] + margin > 0))
            footprint_counts[scan, node] = np.count_nonzero(support)
        else:
            support = centers
        if not support.any():
            status.append("geometric support absent")
            populations.append(None)
            continue
        try:
            for layer in stack.layers:
                layer.permittivity(energy)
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
                               frozen(center_counts), frozen(footprint_counts))
