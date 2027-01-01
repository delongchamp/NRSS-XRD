"""Bounded elastic DWBA blocks over spectral nodes and independent populations."""

from collections import defaultdict

import numpy as np

from ._pixel_convergence import PIXEL_ABSOLUTE_TOLERANCE, REQUIRED_PASSES, successive_passes
from .conventions import wavelength_A
from .ensemble import probabilities
from .layers import _solve_modes
from .layered_scattering import _attenuated_repeat, _coherent_regions, _complex_expm1, _surface_basis, _uniform_phase
from .optics import atomic_f0
from .polarization import analyzer_reference, outgoing_analyzers, surface_azimuth


class IncompatibleSpectralPopulation(ValueError):
    """Optical donors require separate batches for their region layouts."""


class SpectralBatch:
    """Native propagation for ordered energy/angle rows and a detector ray tile.

    Each column of compatible regions retains a group index and the caller
    combines independently occupied groups only after its Jones projection.
    """

    def __init__(self, medium, stack, energies, directions, populations, weights, beams, rays, analyzer,
                 *, pose_block, workspace_bytes, broadcast_optics=True):
        self.medium = medium
        self.stack = stack
        self.names = tuple(layer.name for layer in stack.layers)
        self.energies = np.asarray(energies)
        self.directions = np.asarray(directions)
        groups = tuple(tuple(row) for row in populations)
        self.mass = probabilities(weights, len(groups[0]))[0]
        if any(len(row) != len(self.mass) for row in groups):
            raise IncompatibleSpectralPopulation("spectral rows must have the same independent population count")
        self.members = tuple(tuple(_coherent_regions(group) if mass > 0. else ()
                                   for group, mass in zip(row, self.mass, strict=True)) for row in groups)
        self.layouts = [
            [tuple((region.layer, region.motif_size, region.uniform_cell is not None) for region in group)
             for group in row] for row in self.members
        ]
        if any(layout != self.layouts[0] for layout in self.layouts[1:]):
            raise IncompatibleSpectralPopulation("spectral rows must preserve coherent region layout")
        self.pose_block = pose_block
        self.workspace_bytes = workspace_bytes
        self.r = len(rays)
        k0 = 2*np.pi/wavelength_A(self.energies)
        unique, inverse = np.unique(self.energies, return_inverse=True)
        if broadcast_optics:
            optical_energy = unique
        else:
            optical_energy = np.broadcast_to(self.energies[:, None], (len(self.energies), self.r))
        epsilon = np.stack([layer.permittivity(optical_energy) for layer in stack.layers], axis=-2)
        ambient = epsilon[..., 0, :]
        if np.any(ambient.imag != 0) or np.any(ambient.real <= 0) or np.any(ambient[..., 0] != ambient[..., 1]):
            raise ValueError("ambient must be lossless, isotropic and have positive permittivity")
        xp = medium.xp
        if broadcast_optics:
            dielectric = xp.asarray(epsilon)
            dielectric_in = dielectric[xp.asarray(inverse)]
            dielectric_out = dielectric_in[:, None]
            ambient_k = k0*np.sqrt(ambient[inverse, 0].real)
        else:
            dielectric_out = xp.asarray(epsilon)
            dielectric_in = dielectric_out[:, 0]
            ambient_k = k0*np.sqrt(ambient[:, 0, 0].real)
        self.q = ambient_k[:, None, None]*(rays[None]-self.directions[:, None])
        self.lateral = xp.asarray(self.q[..., :2])
        self.norm_q = np.linalg.norm(self.q, axis=-1)
        angle_in = np.rad2deg(np.arcsin(-self.directions[:, 2]))
        angle_out = np.rad2deg(np.arcsin(rays[:, 2]))
        self.azi_in = np.rad2deg(surface_azimuth(self.directions))
        self.azi_out = np.rad2deg(surface_azimuth(rays, reciprocal=True))
        self.modes_in = tuple(_solve_modes(medium, stack, k0, dielectric_in, angle_in, key) for key in "sp")
        self.modes_out = tuple(
            _solve_modes(medium, stack, k0[:, None], dielectric_out, angle_out[None], key) for key in "sp")
        incoming = np.stack([_surface_basis(k) for k in self.directions])
        reference = outgoing_analyzers(self.directions[0], rays, None, default="surface")[0]
        analyzer = analyzer_reference(analyzer)
        selected = np.stack([outgoing_analyzers(k, rays, analyzer, default="surface")[0]
                             for k in self.directions])
        self.analyzers = xp.asarray(selected @ reference.swapaxes(-1, -2))
        density = []
        for beam, basis in zip(beams, incoming, strict=True):
            fields = beam.fields([0.])
            if fields is None:
                density.append(basis @ beam.coherencies @ basis.T)
            else:
                coefficients = fields @ basis.T
                density.append(coefficients[..., :, None]*coefficients.conj()[..., None, :])
        self.density = xp.asarray(np.stack(density))
        self.trace = dict(native_mode_shape=[len(self.energies), self.r, len(stack.layers)],
                          distinct_energies=len(unique), propagation_solves=4,
                          incident_mode_rows=2*len(self.energies), reciprocal_mode_rows=2*len(self.energies)*self.r,
                          permittivity_upload_bytes=epsilon.nbytes, phase_shapes=[], pose_blocks=0,
                          uniform_cell_blocks=0)

    def _layer_fields(self, name):
        """Return the two physical interface anchors and their signed slopes."""
        xp = self.medium.xp
        index = self.names.index(name)
        top = 0. if index == 0 else self.stack.interface_depth_A[index-1]
        bottom = self.stack.interface_depth_A[index] if index < len(self.names)-1 else top
        incident, reverse = [], []
        for anchor in (top, bottom):
            incident.append(xp.stack([m.field(name, anchor, azimuth_deg=self.azi_in, return_paths=True)
                                      for m in self.modes_in], axis=1))
            reverse.append(xp.stack([(-1 if p == 0 else 1)*m.field(
                name, anchor, azimuth_deg=self.azi_out, return_paths=True)
                for p, m in enumerate(self.modes_out)], axis=2))
        # The sums below take their nearest physical endpoint separately for each path pair.
        inc = xp.stack([incident[0][..., 0, :], incident[1][..., 1, :]], axis=-2)
        rev = xp.stack([reverse[0][..., 0, :], reverse[1][..., 1, :]], axis=-2)
        si = xp.stack([m.depth_wave_number_Ainv[..., index] for m in self.modes_in], axis=1)
        so = xp.stack([m.depth_wave_number_Ainv[..., index] for m in self.modes_out], axis=2)
        signed = xp.asarray([1., -1.])
        slope = (so[:, :, :, None, None, None]*signed[None, None, None, None, :, None]
                 + si[:, None, None, :, None, None]*signed[None, None, None, None, None, :])
        return top, bottom, inc, rev, slope

    def _paths(self, rows, fields):
        xp = self.medium.xp
        top, bottom, incoming, reverse, slope = fields
        geometry = [[region._geometry() for region in row] for row in rows]
        positions = np.asarray([[entry[0] for entry in row] for row in geometry])
        vectors = np.asarray([[entry[1] for entry in row] for row in geometry])
        counts = np.asarray([[entry[2] for entry in row] for row in geometry])
        endpoints = -vectors[..., 2, :]*(counts-1)
        near = -positions[..., 2].max(axis=-1)+np.minimum(endpoints, 0).sum(axis=-1)
        far = -positions[..., 2].min(axis=-1)+np.maximum(endpoints, 0).sum(axis=-1)
        compensated = rows[0][0].uniform_cell is not None
        if compensated:
            cells = [[region._cell_geometry(self.stack) for region in row] for row in rows]
            near = np.asarray([[entry[1] for entry in row] for row in cells])
            far = np.asarray([[entry[2] for entry in row] for row in cells])
            self.trace["uniform_cell_blocks"] += 1
        name = rows[0][0].layer
        index = self.names.index(name)
        if (not np.all(np.isfinite(near)) or not np.all(np.isfinite(far))
                or (index > 0 and np.any(near < top)) or (index < len(self.names)-1 and np.any(far > bottom))):
            raise ValueError(f"population exceeds layer {name!r}")
        near = xp.asarray(near)[:, None, :, None, None, None, None]
        far = xp.asarray(far)[:, None, :, None, None, None, None]
        slope = slope[:, :, None]
        anchor = xp.where(slope.imag >= 0, near, far)
        depth_shift = 0.
        lateral_shift = 0.
        shape = 1.
        for axis in range(3):
            if np.all(counts[..., axis] == 1):
                continue
            step = vectors[..., :, axis]
            lateral_step = xp.einsum("erj,eaj->era", self.lateral, xp.asarray(step[..., :2]))[..., None, None, None, None]
            depth_step = xp.asarray(-step[..., 2])[:, None, :, None, None, None, None]
            copies = xp.asarray(counts[..., axis])[:, None, :, None, None, None, None]
            increment = 1j*(slope*depth_step-lateral_step)
            invert = increment.real > 0
            depth_shift = depth_shift + xp.where(invert, (copies-1)*depth_step, 0.)
            lateral_shift = lateral_shift + xp.where(invert, (copies-1)*lateral_step, 0.)
            shape = shape*_attenuated_repeat(xp, xp.where(invert, -increment, increment), copies)

        e, a, s = positions.shape[:3]
        self.trace["phase_shapes"].append([e, self.r, a, s])
        inc_rate = (slope*0 + xp.stack([m.depth_wave_number_Ainv[..., index] for m in self.modes_in], axis=1)
                    [:, None, None, None, :, None, None])
        rev_rate = (slope*0 + xp.stack([m.depth_wave_number_Ainv[..., index] for m in self.modes_out], axis=2)
                    [:, :, None, :, None, None, None])
        path = xp.asarray([0, 1])
        in_distance = xp.where(path == 0, anchor-top, bottom-anchor)
        out_distance = xp.where(path[:, None] == 0, anchor-top, bottom-anchor)
        optical_phase = xp.exp(1j*(inc_rate*in_distance+rev_rate*out_distance))
        minimum = 16*e*self.r*a*16*(8 if compensated else 4)
        site_limit = max(1, self.workspace_bytes//minimum)
        channels = xp.zeros((e, self.r, a, 2, 2, 2, 2), dtype=xp.complex128)
        tensors = np.asarray([[region._contrast*region._occupancy[:, None, None]
                               for region in row] for row in rows])
        # Translating to the first local site keeps nearly cancelling motif phases small.
        if compensated:
            base = np.asarray([[entry[5] for entry in row] for row in cells])
            offsets = np.asarray([[entry[7] for entry in row] for row in cells])
            edges = xp.asarray([[entry[6] for entry in row] for row in cells])
            cell_xy = xp.einsum("erj,eajk->erak", self.lateral, edges[..., :2, :])
            edge_xy = cell_xy[:, :, :, None, None, None, None, :]
            edge_depth = -edges[:, None, :, None, None, None, None, 2, :]
        else:
            base = positions[..., 0, :]
            offsets = np.asarray([[region._offsets-region._offsets[0] for region in row] for row in rows])
        base_phase = xp.einsum("erj,eaj->era", self.lateral, xp.asarray(base[..., :2]))
        common = 1j*(slope*(-xp.asarray(base[..., 2])[:, None, :, None, None, None, None]
                            + depth_shift-anchor)-base_phase[..., None, None, None, None]-lateral_shift)
        for first in range(0, s, site_limit):
            part = slice(first, first+site_limit)
            local = xp.asarray(offsets[..., part, :])
            lateral = xp.einsum("erj,easj->eras", self.lateral, local[..., :2])
            site_xy = lateral[:, :, :, None, None, None, None, :]
            site_depth = -local[:, None, :, None, None, None, None, :, 2]
            if compensated:
                phase = _uniform_phase(xp, slope, common, edge_xy, edge_depth, site_xy, site_depth)
            else:
                delta = 1j*(slope[..., None]*site_depth - site_xy)
                phase = xp.exp(common[..., None]+delta)
            form = xp.einsum("erabcuvs,easij->erabcuvij", phase, xp.asarray(tensors[..., part, :, :]))
            if not compensated and s <= 32:
                stable = abs(delta).max(axis=-1) < .05
                # Sum the constant amplitude before adding small phase corrections.
                total = np.sum(tensors[..., part, :, :], axis=-3, dtype=np.clongdouble).astype(np.complex128)
                correction = xp.einsum("erabcuvs,easij->erabcuvij", _complex_expm1(xp, delta),
                                       xp.asarray(tensors[..., part, :, :]))
                centered = xp.exp(common[..., None, None])*(xp.asarray(total)[:, None, :, None, None, None, None]
                                                               + correction)
                form = xp.where(stable[..., None, None], centered, form)
            channels += xp.einsum("erbui,erabcuvij,ecvj->erabcuv", reverse, form, incoming)
            # Isotropic elastic differences share the same phase and occupancy.
            elastic = defaultdict(lambda: np.zeros((e, a, s)))
            coefficients = {}
            for ei, row in enumerate(rows):
                for ai, region in enumerate(row):
                    for element, weight in region._elastic_terms:
                        key = (element, region._elastic_reference)
                        elastic[key][ei, ai] = weight*region._occupancy
            for key, weight in elastic.items():
                element, reference = key
                coefficients[key] = xp.asarray(atomic_f0(element, self.norm_q)-atomic_f0(element, reference))
                factor = xp.einsum("erabcuvs,eas->erabcuv", phase, xp.asarray(weight[..., part]))
                overlap = xp.einsum("erbui,ecvi->erbcuv", reverse, incoming)
                channels += factor*overlap[:, :, None]*coefficients[key][:, :, None, None, None, None, None]
        return channels*optical_phase*shape

    def evaluate(self, *, return_paths=False):
        """Project native Jones powers, with optional per-group four-path diagnostics."""
        xp = self.medium.xp
        energy = len(self.energies)
        output = xp.zeros((energy, self.r, 2, self.density.shape[1]))
        diagnostics = {}
        fields = {}
        active = np.flatnonzero(self.mass)
        for first in range(0, len(active), self.pose_block):
            groups = active[first:first+self.pose_block]
            # Cap the pair workspace before forming the dense path array.
            max_pose = max(1, self.workspace_bytes//(energy*self.r*16*16*24))
            for start in range(0, len(groups), max_pose):
                inds = groups[start:start+max_pose]
                self.trace["pose_blocks"] += 1
                jones_paths = xp.zeros((energy, self.r, len(inds), 2, 2, 2, 2), dtype=xp.complex128)
                buckets = defaultdict(list)
                for local, group in enumerate(inds):
                    for region_index, layout in enumerate(self.layouts[0][group]):
                        # Repeated regions of one type must retain their coherent order.
                        buckets[(region_index, *layout)].append((local, group))
                for (region_index, name, _, _), columns in buckets.items():
                    if name not in fields:
                        fields[name] = self._layer_fields(name)
                    rows = [[row[group][region_index] for _, group in columns] for row in self.members]
                    local = [column for column, _ in columns]
                    jones_paths[:, :, local] += self._paths(rows, fields[name])
                jones = self.analyzers[:, :, None] @ jones_paths.sum(axis=(-1, -2))
                measured = xp.einsum("erabi,ecij,erabj->erabc", jones, self.density, jones.conj()).real
                output += xp.einsum("a,erabc->erbc", xp.asarray(self.mass[inds]), measured)
                if return_paths:
                    diagnostics.update({int(group): jones_paths[:, :, i] for i, group in enumerate(inds)})
        return output, diagnostics


def execute_tiles(medium, scan, slots, rays, settings, traces):
    """Evaluate a common ray block and return its ordered host powers and q."""
    energy = [scan.illumination.nodes_eV[slot] for slot in slots]
    beams = [scan.illumination.beam_at(*slot) for slot in slots]
    groups = [scan.members[np.ravel_multi_index(slot, scan.illumination.weights.shape)] for slot in slots]
    from .coherence_window import CoherenceDomain

    windows = any(isinstance(region.domain, CoherenceDomain)
                  for row in groups for group in row for region in _coherent_regions(group))
    if windows:
        from .layered_scattering import LayeredScattering

        powers, transfer, executed = [], [], {}
        workspace = settings["workspace_bytes"]
        with medium.context():
            for node, beam, population in zip(energy, beams, groups, strict=True):
                plan = LayeredScattering(scan.stack, node, beam.k_in, rays, backend=medium.name,
                                         device=medium.device, trial_workspace_bytes=workspace)
                power = plan.population(population, weights=scan.weights, fields=beam.fields([0.]),
                                        coherency=beam.coherencies, analyzer_basis=scan.analyzer_basis,
                                        window_method="path_fast")
                powers.append(power)
                transfer.append(plan.q_lab_Ainv)
                for method, count in plan.population_recipes.items():
                    executed[method] = executed.get(method, 0)+count
            data = medium.to_host(medium.xp.stack(powers))
        traces.append(dict(native_mode_shape=[len(energy), len(rays), len(scan.stack.layers)],
                           window_methods=executed, execution_kind="ordered_window_overlap"))
        return data, np.stack(transfer)
    with medium.context():
        try:
            batch = SpectralBatch(medium, scan.stack, energy, [beam.k_in for beam in beams], groups,
                                  scan.weights, beams, rays, scan.analyzer_basis, **settings)
        except IncompatibleSpectralPopulation:
            if len(slots) == 1:
                raise
            rows = [execute_tiles(medium, scan, [slot], rays, settings, traces) for slot in slots]
            return tuple(np.concatenate(part, axis=0) for part in zip(*rows, strict=True))
        value, _ = batch.evaluate()
        result = medium.to_host(value)
    traces.append(batch.trace)
    return result, batch.q


def run_spectral_scan(scan, medium, *, ray_block, energy_block, pose_block, workspace_bytes,
                      relative, max_order, broadcast_optics, tile_order):
    """Keep coverage, pixel convergence and reporting order separate for every node."""
    from .pixel_integral import _footprint, _pixel_orders, _pixel_phase_model, _pixel_sampling, _sample_pixel

    if (type(energy_block) is not int or not 1 <= energy_block <= 32
            or type(pose_block) is not int or pose_block <= 0):
        raise ValueError("energy_block must be in [1,32] and pose_block must be positive")
    if tile_order not in ("energy_major", "ray_major"):
        raise ValueError("tile_order must be energy_major or ray_major")
    if type(broadcast_optics) is not bool:
        raise ValueError("broadcast_optics must be boolean")
    if type(workspace_bytes) is not int or workspace_bytes < 4096:
        raise ValueError("spectral_batch requires a workspace of at least 4096 bytes")
    if scan.aperture is not None:
        raise ValueError("spectral_batch currently requires a common detector ray footprint")
    if not np.isfinite(relative) or relative < 0 or type(max_order) is not int or max_order < 3:
        raise ValueError("spectral_batch requires nonnegative rtol and max_order of at least three")

    slot_shape = scan.illumination.weights.shape
    shape = (*slot_shape, *scan.panel.shape)
    fields = scan.illumination.beam.fields([0.])
    states = len(scan.illumination.beam.coherencies) if fields is None else len(fields)
    power = np.full((*shape, 2, states), np.nan)
    integral = np.full_like(power, np.nan)
    solid_angle = np.full(shape, np.nan)
    q = np.full((*shape, 3), np.nan)
    support = scan._planned_support.copy()
    traces = []
    settings = dict(pose_block=pose_block, workspace_bytes=workspace_bytes, broadcast_optics=broadcast_optics)
    slots = [slot for slot, members in zip(np.ndindex(slot_shape), scan.members, strict=True) if members is not None]
    for slot, geometry in zip(np.ndindex(slot_shape), scan._geometry, strict=True):
        if geometry is None:
            continue
        energy = scan.illumination.nodes_eV[slot]
        ambient = scan.stack.layers[0].permittivity(energy)[0].real if slot in slots else 1.
        q[slot] = np.sqrt(ambient)*geometry.q_lab_xyz.values[0]
        if slot not in slots:
            support[slot] = False
        elif scan.pixel_integral:
            solid_angle[slot] = 0.
        else:
            solid_angle[slot] = geometry.solid_angle_sr.values
    if not slots:
        return power, integral, solid_angle, q, support, traces
    index = np.ravel_multi_index(slots[0], slot_shape)
    geometry = scan._geometry[index]
    rays = geometry.k_out_unit.values.reshape(-1, 3)
    positions = geometry.position_xyz_mm.values.reshape(-1, 3)
    relevant = np.flatnonzero(support.reshape((-1, len(rays))).any(axis=0))
    blocks = [slots[i:i+energy_block] for i in range(0, len(slots), energy_block)]

    def distribute(block, indices):
        chunk, _ = execute_tiles(medium, scan, block, rays[indices], settings, traces)
        for slot, values in zip(block, chunk, strict=True):
            selected = support[slot].ravel()[indices]
            live = indices[selected]
            omega = geometry.solid_angle_sr.values.ravel()[live]
            power[slot].reshape(-1, 2, states)[live] = values[selected]
            integral[slot].reshape(-1, 2, states)[live] = values[selected]*omega[:, None, None]
            solid_angle[slot].ravel()[live] = omega

    # The same workspace ceiling limits the cross-product independently of user ray/pose caps.
    rays_per_tile = min(ray_block, max(1, workspace_bytes//(energy_block*16*16*24)))
    if not scan.pixel_integral:
        ray_tiles = [relevant[i:i+rays_per_tile] for i in range(0, len(relevant), rays_per_tile)]
        if tile_order == "energy_major":
            for block in blocks:
                for tile in ray_tiles:
                    distribute(block, tile)
        else:
            for tile in ray_tiles:
                for block in blocks:
                    distribute(block, tile)
        return power, integral, solid_angle, q, support, traces

    panel = scan._solve_panel
    axes = np.stack([panel.u_hat, panel.v_hat])
    distance = np.cross(*axes) @ panel.reference_xyz_mm
    orders = _pixel_orders(max_order)
    phase_models = {slot: _pixel_phase_model(
        scan.stack, scan.illumination.nodes_eV[slot], scan.members[np.ravel_multi_index(slot, slot_shape)],
        scan.weights, "dwba") for slot in slots}
    footprints = {}
    for pixel in np.flatnonzero(geometry.roi.values):
        v, u = np.unravel_index(pixel, panel.shape)
        item = _footprint(positions[pixel], axes, panel.pitch_mm)
        footprints[pixel] = item
        for slot in slots:
            solid_angle[(*slot, v, u)] = item[2]
    for pixel in relevant:
        v, u = np.unravel_index(pixel, panel.shape)
        triangles, _, angle = footprints[pixel]
        if not len(triangles) or angle == 0:
            for slot in slots:
                support[(*slot, v, u)] = False
            continue
        previous, stable = {}, {}
        live = [slot for slot in slots if support[(*slot, v, u)]]
        sampling = {slot: _pixel_sampling(positions[pixel], axes, panel.pitch_mm, phase_models[slot], max_order)
                    for slot in live}
        for order in orders:
            remaining = [slot for slot in live if sampling[slot][1] > order]
            eligible = defaultdict(list)
            for slot in live:
                panels, minimum, critical = sampling[slot]
                if minimum <= order:
                    eligible[panels, critical].append(slot)
            for (panels, critical), group in eligible.items():
                directions, weights = _sample_pixel(positions[pixel], axes, panel.pitch_mm, triangles,
                                                     order, distance, panels, critical=critical)
                for first in range(0, len(group), energy_block):
                    block = group[first:first+energy_block]
                    signal = np.zeros((len(block), 2, states))
                    for start in range(0, len(directions), rays_per_tile):
                        part = slice(start, start+rays_per_tile)
                        values, _ = execute_tiles(medium, scan, block, directions[part], settings, traces)
                        signal += np.einsum("r,erci->eci", weights[part], values)
                    for slot, value in zip(block, signal, strict=True):
                        if slot in previous:
                            stable[slot] = successive_passes(stable[slot], value, value - previous[slot],
                                                            PIXEL_ABSOLUTE_TOLERANCE, relative)
                        else:
                            stable[slot] = 0
                        previous[slot] = value
                        if stable[slot] < REQUIRED_PASSES:
                            remaining.append(slot)
                            continue
                        cell = (*slot, v, u)
                        integral[cell] = value
                        solid_angle[cell] = angle
                        power[cell] = value/angle
                        traces[-1].setdefault("resolved_pixel_orders", []).append(
                            [*slot, int(v), int(u), int(order), *map(int, panels), len(weights)])
                        if critical:
                            traces[-1].setdefault("pixel_critical_modes", []).append(
                                [*slot, int(v), int(u), list(critical)])
            live = remaining
            if not live:
                break
        if live:
            slot = live[0]
            panels, minimum, critical = sampling[slot]
            raise ValueError(f"unresolved pixel integral at scan {slot[0]}, node {slot[1]}, v/u {[v, u]}; "
                             f"phase order {minimum}, order cap {max_order}, panels {panels}, "
                             f"nearby critical modes {critical}")
    return power, integral, solid_angle, q, support, traces
