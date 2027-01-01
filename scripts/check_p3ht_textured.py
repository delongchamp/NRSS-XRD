"""Resolve a shaped or uniform normal-spin Dudenko scan on physical detector regions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from NRSS_XRD import Beam, DetectorPanel, LayeredScattering, ScatteringRegion, atomic_f0, layered_pixel_integral
from NRSS_XRD.conventions import wavelength_A
from check_p3ht_dwba import fixture, layer_optics, motif, motif_cell
from check_layer_fields import data


ENERGIES = [2476.0, 2477.6, 2478.2, 2477.6]
DEPTHS = [240., 500., 760.]
DEPTH_WEIGHTS = [.2, .5, .3]


def shaped(angles):
    return 1 + .55*np.cos(angles - .51) + .23*np.sin(2*(angles + .39))


def spin_grid(count, shift, density):
    angles = 2*np.pi*(np.arange(count)+shift)/count
    weights = np.ones(count) if density is None else density(angles)
    return angles, weights/weights.sum()


def region_at(grain, contrast, domain, rotation, depth):
    return ScatteringRegion.from_crystal("P3HT", grain, contrast, domain=domain,
                                        origin_A=[0, 0, -depth], rotation=rotation, uniform_cell=motif_cell(grain))


def tensor_setup(packet, crystal, energy, order=None):
    table = data(packet/"reference/gi/S_anomalous.csv")
    matches = np.flatnonzero(abs(table["energy_eV"]-energy) < 1e-10)
    if len(matches) != 1:
        raise ValueError(f"expected one native sulfur row at {energy} eV")
    grain, contrast, q0 = motif(crystal, energy, table[matches[0]], order)
    if order is None:
        elastic = {element: (np.asarray(crystal.elements) == element).astype(float) for element in ("C", "H", "S")}
        return grain, contrast, q0, elastic
    _, raw = np.polynomial.legendre.leggauss(order)
    volume_mass = np.einsum("i,j,k->ijk", raw/2, raw/2, raw/2).ravel()
    elastic = {}
    for element in ("C", "H", "S"):
        sites = (np.asarray(crystal.elements) == element)*crystal.occupancy
        elastic[element] = np.r_[sites, -sites.sum()*volume_mass]
    return grain, contrast, q0, elastic


def worst(candidate, reference, q, omega):
    peak = reference.max(axis=0)
    delta = candidate-reference
    scaled = np.divide(delta, peak, out=np.zeros_like(delta), where=peak > 0)
    index = np.unravel_index(abs(scaled).argmax(), scaled.shape)
    ref_area = np.einsum("r,rce->ce", omega, reference)
    diff_area = np.einsum("r,rce->ce", omega, delta)
    relative_area = np.divide(diff_area, ref_area, out=np.zeros_like(ref_area), where=ref_area > 0)
    zero_error = abs(delta[:, peak == 0]).max(initial=0.)
    zero_integral = abs(diff_area[ref_area == 0]).max(initial=0.)
    return dict(error_over_peak=float(abs(scaled).max()), signed_e2=float(delta[index]),
                q_Ainv=q[index[0]].tolist(), analyzer_incident=list(map(int, index[1:])),
                signed_relative_areas=relative_area.tolist(), reference_area=ref_area.tolist(),
                zero_peak_e2=float(zero_error), zero_integral_e2_sr=float(zero_integral))


def check_fit_budget(row, pointwise, integrated):
    if (row["error_over_peak"] > pointwise or abs(np.asarray(row["signed_relative_areas"])).max() > integrated
            or row["zero_peak_e2"] > 1e-12 or row["zero_integral_e2_sr"] > 1e-14):
        raise ValueError(f"independent angular refinement failed {row}")


def explicit_ray(solver, grain, contrast, q0, elastic, domain, base, angles, weights, field):
    q_abs = np.linalg.norm(solver.q_lab_Ainv[0])
    tensor = contrast + sum((atomic_f0(el, q_abs)-atomic_f0(el, q0))*w for el, w in elastic.items())[:, None, None]*np.eye(3)
    groups, population = [], []
    spins = Rotation.from_rotvec(np.column_stack((0*angles, 0*angles, angles))).as_matrix()
    for depth, mass in zip(DEPTHS, DEPTH_WEIGHTS, strict=True):
        groups.extend(region_at(grain, tensor, domain, spin @ base, depth) for spin in spins)
        population.extend(mass*weights)
    return solver.backend.to_host(solver.population(groups, weights=population, fields=field))[0]


def observer(panel, energy, beam):
    geometry = panel.geometry(beam, [energy])
    valid = geometry.valid.values[0]
    return (geometry, valid, geometry.k_out_unit.values[valid], geometry.q_lab_xyz.values[0, valid],
            geometry.solid_angle_sr.values[valid], np.flatnonzero(valid))


def pixels(stack, grain, contrast, q0, elastic, domain, base, beam, energy, peak_panel, backend, output):
    """Independent tensor-product footprint integration on rectangular live subareas."""
    peak_point = peak_panel.geometry(beam, [energy]).position_xyz_mm.values[2, 6]
    cases = [("peak_flank", peak_point, .172), ("critical", [145., 0., 1.28], .075),
             ("clipped", [145., 0., -.14*.172], .172)]
    angles, mass = spin_grid(7, .421, shaped)
    poses = Rotation.from_rotvec(np.column_stack((0*angles, 0*angles, angles))).as_matrix() @ base
    rows = []
    for label, center, pitch in cases:
        center = np.asarray(center)
        panel = DetectorPanel((1, 1), center, (pitch, pitch), u_hat=[0, 1, 0], v_hat=[0, 0, 1])
        # This finite-population pixel exercise uses q-independent contrast at the pixel's q.
        along = center.copy()
        along[-1] = max(0., along[-1])
        q = (along/np.linalg.norm(along)-beam.k_in)*(2*np.pi/wavelength_A(energy))
        tensor = contrast + sum((atomic_f0(el, np.linalg.norm(q))-atomic_f0(el, q0))*w
                                for el, w in elastic.items())[:, None, None]*np.eye(3)
        members = [region_at(grain, tensor, domain, pose, 500.) for pose in poses]
        result = layered_pixel_integral(stack, [energy], beam, panel, members, weights=mass,
                                        recipe="compact", backend=backend, rtol=1e-6, max_order=33)
        observed = result.I_pixel_analyzed.values[0, 0, 0]
        assert result.pixel_resolved.values[0, 0, 0], result
        z0, z1 = max(0., center[2]-pitch/2), center[2]+pitch/2
        y0, y1 = center[1]-pitch/2, center[1]+pitch/2
        refs = []
        for order in (19, 25):
            nodes, w = np.polynomial.legendre.leggauss(order)
            y, z = np.meshgrid(y0+(y1-y0)*(1+nodes)/2, z0+(z1-z0)*(1+nodes)/2, indexing="ij")
            positions = np.column_stack((np.full(y.size, center[0]), y.ravel(), z.ravel()))
            radii = np.linalg.norm(positions, axis=1)
            rays = positions/radii[:, None]
            omega = center[0]/radii**3 * (w[:, None]*w).ravel() * ((y1-y0)*(z1-z0)/4)
            parts = []
            for start in range(0, len(rays), 64):
                solver = LayeredScattering(stack, energy, beam.k_in, rays[start:start+64], backend=backend)
                p = solver.population(members, weights=mass, fields=beam.fields([0.]))
                parts.append(solver.backend.to_host(p))
            refs.append(np.einsum("r,rce->ce", omega, np.concatenate(parts)))
        reference = refs[-1]
        assert np.all(abs(refs[0]-reference) <= 1e-7*reference + 1e-15)
        assert np.all(abs(observed-reference) <= 1e-6*reference + 1e-14)
        if label == "clipped":
            np.testing.assert_allclose(result.pixel_valid_area_fraction.values.item(), .36, atol=1e-14)
        rows.append(dict(pixel=label, center_mm=center.tolist(), pitch_mm=pitch,
                         area_fraction=result.pixel_valid_area_fraction.values.item(), expected=reference.tolist(),
                         observed=observed.tolist(), signed_error=(observed-reference).tolist()))
        print("pixel", label, flush=True)
    (output/"footprints.json").write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")


def run(packet, backend, output, run_pixels):
    output.mkdir()
    start = perf_counter()
    e0, crystal, _, domain, *_ = fixture(packet)
    q0 = 2*np.pi*np.linalg.norm(np.linalg.inv(crystal.cell_A)[0])
    sv = Beam.grazing(1.6, "s")
    s, p = sv.polarization, np.cross(sv.k_in, sv.polarization)
    field = np.asarray([s, p, .6*s+.8j*p])
    beam = Beam(sv.k_in, fields=field)
    alpha = np.deg2rad(1.6)
    target_exit = 2*np.arcsin(q0*wavelength_A(e0)/(4*np.pi))-alpha
    q_target = np.array([np.cos(target_exit)-np.cos(alpha), 0, np.sin(target_exit)+np.sin(alpha)])
    theta = np.arctan2(q_target[0], q_target[2])-np.pi/2
    base = Rotation.from_euler("yx", [theta-.025, .23]).as_matrix()
    peak = DetectorPanel((13, 17), [145., 0., 145.*np.tan(target_exit)], (1.45, 1.45),
                         u_hat=[0, 1, 0], v_hat=[0, 0, 1])
    critical = DetectorPanel((3, 7), [145., 0., 1.28], (.172, .172),
                             u_hat=[0, 1, 0], v_hat=[0, 0, 1])
    rows = []
    archive = {}
    for slot, energy in enumerate(ENERGIES):
        stack, _, _ = layer_optics(packet, energy)
        grain, contrast, qref, elastic = tensor_setup(packet, crystal, energy)
        for panel, label in ((peak, "peak"), (critical, "critical")):
            geom, live, rays, q, omega, ids = observer(panel, energy, beam)
            _, _, _, nominal_q, _, _ = observer(panel, e0, beam)
            if label == "peak":
                radius = np.linalg.norm(q, axis=1)
                assert radius.min() < qref < radius.max()
            journal = dict(scan=slot, energy_eV=energy, panel=label, live=len(rays), shape=panel.shape,
                           grids=[], q_range_Ainv=[np.linalg.norm(q, axis=1).min(), np.linalg.norm(q, axis=1).max()])
            rows.append(journal)
            solver = LayeredScattering(stack, energy, beam.k_in, rays, backend=backend, recipe="compact")
            plans = [solver.prepare_azimuth(region_at(grain, contrast, domain, base, z),
                                            elastic_terms=elastic, elastic_reference_Ainv=qref) for z in DEPTHS]
            try:
                for distribution, density, bandwidth in (("uniform", None, 0), ("shaped", shaped, 2)):
                    t = perf_counter()
                    core = [plan.average(density, fields=field, density_bandwidth=bandwidth) for plan in plans]
                    power = sum(w*solver.backend.to_host(row.power) for w, row in zip(DEPTH_WEIGHTS, core, strict=True))
                    reference = []
                    for count, shift in ((147, .413), (211, .737)):
                        angles, weights = spin_grid(count, shift, density)
                        reference.append(sum(w*solver.backend.to_host(plan.run(angles, weights=weights, fields=field).power)
                                             for w, plan in zip(DEPTH_WEIGHTS, plans, strict=True)))
                    fine = worst(*reference, q, omega)
                    check_fit_budget(fine, 5e-5, 1e-5)
                    checks = worst(power, reference[-1], q, omega)
                    check_fit_budget(checks, 5e-4, 1e-4)
                    radii = np.linalg.norm(q, axis=1)
                    fixed = abs(np.linalg.norm(nominal_q, axis=1)-qref) <= .047
                    moving = abs(radii-qref) <= .047
                    journal["grids"].append(dict(texture=distribution, wall_s=perf_counter()-t,
                                                 direct_history=[z.diagnostics["history"] for z in core],
                                                 last_shifted_change=fine, residual=checks, fixed_pixels=int(fixed.sum()),
                                                 moving_pixels=int(moving.sum()),
                                                 fixed_area=np.einsum("r,rce->ce", omega[fixed], power[fixed]).tolist()
                                                 if fixed.any() else None,
                                                 moving_area=np.einsum("r,rce->ce", omega[moving], power[moving]).tolist()
                                                 if moving.any() else None))
                    name = f"{slot}-{label}-{distribution}"
                    shaped_power = np.full((*live.shape, 2, 3), np.nan)
                    shaped_power.reshape(-1, 2, 3)[ids] = power
                    archive[name] = shaped_power
                    archive[f"{name}-reference"] = reference[-1]
                if slot == 1:
                    nodes, weights = spin_grid(31, .587, shaped)
                    controls = []
                    for index in sorted(set([0, len(rays)//2, len(rays)-1])):
                        exact = LayeredScattering(stack, energy, beam.k_in, rays[index:index+1], backend=backend)
                        expected = explicit_ray(exact, grain, contrast, qref, elastic, domain, base, nodes, weights, field)
                        computed = sum(w*solver.backend.to_host(plan.run(nodes, weights=weights, fields=field).power)[index]
                                       for w, plan in zip(DEPTH_WEIGHTS, plans, strict=True))
                        np.testing.assert_allclose(computed, expected, rtol=1e-9, atol=1e-12)
                        controls.append(dict(ray=index, q_Ainv=q[index].tolist(),
                                             signed_error_e2=(computed-expected).tolist(), reference_e2=expected.tolist()))
                    journal["finite_expanded_controls"] = controls
            finally:
                for plan in plans:
                    plan.release()
            archive[f"{slot}-{label}-q"] = geom.q_lab_xyz.values[0]
            archive[f"{slot}-{label}-corners"] = geom.q_lab_corners_xyz.values[0]
            print(slot, energy, label, "checks passed", flush=True)
            (output/"scan.json").write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")
    for label in ("peak", "critical"):
        for tag in ("uniform", "shaped"):
            np.testing.assert_array_equal(archive[f"1-{label}-{tag}"], archive[f"3-{label}-{tag}"])
            if label != "critical":
                assert not np.allclose(archive[f"0-{label}-{tag}"], archive[f"1-{label}-{tag}"])
    np.savez(output/"scan-maps.npz", **archive)
    files = [packet/f"reference/{name}" for name in ("mcneill/P3HT_Dudenko.cif", "gi/S_anomalous.csv", "layer/optics.csv")]
    (output/"configuration.json").write_text(json.dumps(dict(
        backend=backend, seconds=perf_counter()-start, energies_eV=ENERGIES, depth_A=DEPTHS, depth_weights=DEPTH_WEIGHTS,
        nominal_q100_Ainv=q0, normal_spin="laboratory +z", base_rotation=base.tolist(), layer="P3HT",
        incidence_deg=1.6, detector_distance_mm=145., peak_pitch_mm=peak.pitch_mm.tolist(),
        critical_pitch_mm=critical.pitch_mm.tolist(), source_sha256={str(f): sha256(f.read_bytes()).hexdigest() for f in files},
    ), indent=2, allow_nan=False)+"\n")
    if run_pixels:
        stack, _, _ = layer_optics(packet, e0)
        grain, contrast, qref, elastic = tensor_setup(packet, crystal, e0)
        pixels(stack, grain, contrast, qref, elastic, domain, base, beam, e0, peak, backend, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=("numpy", "cupy"), default="numpy")
    parser.add_argument("--pixels", action="store_true")
    opts = parser.parse_args()
    run(opts.packet, opts.backend, opts.output, opts.pixels)
