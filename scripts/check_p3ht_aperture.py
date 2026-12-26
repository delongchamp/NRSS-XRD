"""Compare fixed and moving physical Dudenko windows at both detector pitches."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from NRSS_XRD import Beam, DetectorPanel, LayeredScattering
from NRSS_XRD.conventions import wavelength_A
from check_p3ht_dwba import fixture, layer_optics
from check_p3ht_textured import (
    DEPTHS, DEPTH_WEIGHTS, ENERGIES, check_fit_budget, observer, region_at, shaped, spin_grid, tensor_setup, worst,
)


def height_at_radius(distance, y, beam, k, radius):
    cosine = 1 - .5*(radius/k)**2

    def projection(z):
        return (distance*beam.k_in[0] + z*beam.k_in[2])/np.sqrt(distance**2 + y*y + z*z) - cosine

    return brentq(projection, 0., 200.)


def area_nodes(y_bounds, z_bounds, distance, beam, k, low, high, orders):
    y_node, wy = np.polynomial.legendre.leggauss(orders[0])
    z_node, wz = np.polynomial.legendre.leggauss(orders[1])
    dy = (y_bounds[1]-y_bounds[0])/2
    y = np.mean(y_bounds) + dy*y_node
    za = np.maximum(z_bounds[0], [height_at_radius(distance, u, beam, k, low) for u in y])
    zb = np.minimum(z_bounds[1], [height_at_radius(distance, u, beam, k, high) for u in y])
    dz = np.maximum(0., (zb-za)/2)
    z = za[:, None] + dz[:, None]*(1+z_node)
    shape = z.shape
    points = np.stack([np.full(shape, distance), np.broadcast_to(y[:, None], shape), z], axis=-1)
    d = np.linalg.norm(points, axis=-1)
    weight = distance/d**3 * (dy*wy*dz)[:, None] * wz
    return (points/d[..., None]).reshape(-1, 3), weight.ravel()


def pixel_window_measure(points, pitch, beam, k, bounds):
    n, w = np.polynomial.legendre.leggauss(24)
    dist = points[0, 0, 0]
    y = points[0, :, 1, None] + pitch*n/2
    limit = np.array([[height_at_radius(dist, p, beam, k, q) for p in y.ravel()] for q in bounds])
    lo, hi = limit.reshape(2, *y.shape)
    z = points[:, 0, 2, None, None]
    lower = np.maximum(z-pitch/2, lo)
    upper = np.minimum(z+pitch/2, hi)
    base = dist**2 + y*y
    def primitive(height):
        return dist*height/(base*np.sqrt(base + height*height))
    return np.maximum(0., primitive(upper)-primitive(lower)) @ (pitch*w/2)


def power_on_rays(stack, energy, beam, rays, grain, contrast, domain, base, elastic, q0, backend, nodes, shift):
    powers = np.zeros((2, len(rays), 2, len(beam.fields([0.]))))
    for start in range(0, len(rays), 256):
        end = min(start+256, len(rays))
        solver = LayeredScattering(stack, energy, beam.k_in, rays[start:end], backend=backend, recipe="compact")
        for depth, mass in zip(DEPTHS, DEPTH_WEIGHTS, strict=True):
            plan = solver.prepare_azimuth(region_at(grain, contrast, domain, base, depth),
                                          elastic_terms=elastic, elastic_reference_Ainv=q0)
            try:
                for i, density in enumerate((None, shaped)):
                    angle, weights = spin_grid(nodes, shift, density)
                    got = plan.run(angle, weights=weights, fields=beam.fields([0.]))
                    powers[i, start:end] += mass*solver.backend.to_host(got.power)
            finally:
                plan.release()
    return powers


def run(packet, output, backend, pitches):
    output.mkdir()
    e0, crystal, _, domain, *_ = fixture(packet)
    q0 = 2*np.pi*np.linalg.norm(np.linalg.inv(crystal.cell_A)[0])
    sv = Beam.grazing(1.6, "s")
    s, p = sv.polarization, np.cross(sv.k_in, sv.polarization)
    beam = Beam(sv.k_in, fields=[s, p, .6*s+.8j*p])
    alpha = np.deg2rad(1.6)
    target = 2*np.arcsin(q0*wavelength_A(e0)/(4*np.pi))-alpha
    transfer = np.array([np.cos(target)-np.cos(alpha), 0., np.sin(target)+np.sin(alpha)])
    base = Rotation.from_euler("yx", [np.arctan2(transfer[0], transfer[2])-np.pi/2-.025, .23]).as_matrix()
    raw, history = {}, []
    k0 = 2*np.pi/wavelength_A(e0)
    bounds = (q0-.047, q0+.047)
    for pitch, count, expected in ((.172, 103, 22), (.075, 233, 15)):
        if pitch not in pitches:
            continue
        panel = DetectorPanel((count, 17), [145., 0., 145.*np.tan(target)], (pitch, pitch),
                              u_hat=[0., 1., 0.], v_hat=[0., 0., 1.])
        geo0, _, _, q_nominal, _, _ = observer(panel, e0, beam)
        pts = geo0.position_xyz_mm.values
        y_range = (pts[0, 0, 1]-pitch/2, pts[0, -1, 1]+pitch/2)
        z_range = (pts[0, 0, 2]-pitch/2, pts[-1, 0, 2]+pitch/2)
        fixed_mask = abs(np.linalg.norm(q_nominal, axis=-1)-q0) <= .047
        fixed_area = pixel_window_measure(pts, pitch, beam, k0, bounds)
        for scan, e in enumerate(ENERGIES):
            started = perf_counter()
            stack, _, _ = layer_optics(packet, e)
            grain, contrast, _, elastic = tensor_setup(packet, crystal, e, 8)
            geometry, valid, rays, q, omega, _ = observer(panel, e, beam)
            k = 2*np.pi/wavelength_A(e)
            moving_mask = abs(np.linalg.norm(q, axis=-1)-q0) <= .047
            n_changed = int(np.sum(moving_mask != fixed_mask))
            assert n_changed == (expected if scan == 0 else 0)
            moving_area = pixel_window_measure(pts, pitch, beam, k, bounds)
            low = power_on_rays(stack, e, beam, rays, grain, contrast, domain, base, elastic, q0, backend, 87, .287)
            center = power_on_rays(stack, e, beam, rays, grain, contrast, domain, base, elastic, q0, backend, 147, .413)
            controls = [worst(a, b, q, omega) for a, b in zip(low, center, strict=True)]
            for control in controls:
                check_fit_budget(control, 1e-6, 1e-6)
            measurements = {}
            for label, limits, weights, mask in (
                ("fixed", np.asarray(bounds)*k/k0, fixed_area, fixed_mask), ("moving", bounds, moving_area, moving_mask),
            ):
                area_values, direct = [], []
                for order, spins, shift in (((7, 43), 107, .371), ((11, 67), 151, .733)):
                    points, measure = area_nodes(y_range, z_range, 145., beam, k, *limits, order)
                    powers = power_on_rays(stack, e, beam, points, grain, contrast, domain, base, elastic, q0,
                                           backend, spins, shift)
                    direct.append(np.einsum("r,trai->tai", measure, powers))
                    area_values.append(measure.sum())
                areas = np.asarray(direct)
                np.testing.assert_allclose(areas[0], areas[1], rtol=1e-6, atol=1e-14)
                np.testing.assert_allclose(area_values[-1], weights.sum(), rtol=2e-8)
                center_weighted = np.einsum("r,trai->tai", weights[valid], center)
                measurements[label] = {
                    "center_integral": np.einsum("r,trai->tai", omega[mask], center[:, mask]).tolist(),
                    "center_with_fractional_measure": center_weighted.tolist(),
                    "direct_area_integral": direct[-1].tolist(), "area_sr": float(area_values[-1]),
                    "refinement_signed_delta": (areas[-1]-areas[0]).tolist(),
                    "center_signed_delta": (center_weighted-areas[-1]).tolist(),
                    "partially_covered_pixels": int(((weights > 0) & (weights < .999999*geometry.solid_angle_sr.values)).sum()),
                }
                raw[f"{pitch}-{scan}-{label}-fraction_sr"] = weights
            raw[f"{pitch}-{scan}-power"] = center.reshape((2, count, 17, 2, 3))
            raw[f"{pitch}-{scan}-q"] = q.reshape(count, 17, 3)
            history.append(dict(pitch_mm=pitch, scan=scan, energy_eV=e, live=int(valid.sum()), center_changed=n_changed,
                                signed_center_refinement=controls, windows=measurements, seconds=perf_counter()-started))
            (output/"windows.json").write_text(json.dumps(history, indent=2, allow_nan=False)+"\n")
            print(pitch, scan, e, "membership changes", n_changed, "seconds", history[-1]["seconds"], flush=True)
        np.testing.assert_array_equal(raw[f"{pitch}-1-power"], raw[f"{pitch}-3-power"])
    np.savez_compressed(output/"phase-space.npz", **raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--backend", choices=("numpy", "cupy"), default="numpy")
    p.add_argument("--pitch", type=float, choices=(.172, .075), action="append")
    args = p.parse_args()
    run(args.packet, args.output, args.backend, args.pitch or [.172, .075])
