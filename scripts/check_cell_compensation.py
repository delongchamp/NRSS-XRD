"""Independent complex spatial background for the Dudenko layer fixture."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from NRSS_XRD import Beam, LayeredScattering
from NRSS_XRD.conventions import wavelength_A
from check_p3ht_dwba import fixture, motif, population, site_response


def boundary_modes(stack, energy, ray, state):
    """Solve field and admittance continuity at all interfaces simultaneously."""
    epsilon = np.asarray([layer.permittivity(energy) for layer in stack.layers])
    k = 2*np.pi/wavelength_A(energy)
    transverse2 = epsilon[0, 0].real * (ray[0]**2 + ray[1]**2)
    et, ez = epsilon.T
    s = state == "s"
    height = np.sqrt(et-transverse2 if s else et*(1-transverse2/ez))
    height = np.where(height.imag < 0, -height, height)
    admittance = height if s else height/et
    thickness = np.r_[0., np.diff(stack.interface_depth_A), 0.]
    travel = np.exp(1j*k*height*thickness)
    matrix = np.zeros((2*len(et), 2*len(et)), dtype=complex)
    target = np.zeros(len(matrix), dtype=complex)
    matrix[0, 0] = matrix[1, -1] = 1.
    target[0] = 1. if s else np.sqrt(epsilon[0, 0].real)
    for interface in range(len(et)-1):
        j = interface
        left, right = 2*j+2, 2*j+3
        matrix[left, 2*j:2*j+4] = [travel[j], 1., -1., -travel[j+1]]
        matrix[right, 2*j:2*j+4] = [
            travel[j]*admittance[j], -admittance[j], -admittance[j+1], travel[j+1]*admittance[j+1],
        ]
    amplitudes = np.linalg.solve(matrix, target).reshape(-1, 2)
    lateral = ray[:2] / np.linalg.norm(ray[:2])
    lateral = np.r_[lateral, 0.]
    transverse = np.array([-lateral[1], lateral[0], 0.])
    direction = (np.broadcast_to(transverse, (len(et), 2, 3)) if s else
                 admittance[:, None, None]*np.array([1, -1])[None, :, None]*lateral
                 + (np.sqrt(transverse2)/ez)[:, None, None]*np.array([0., 0., 1.]))
    return k*height, amplitudes[..., None]*direction


def paths_at_center(modes, layer, top, bottom, depth):
    kz, field = modes
    phase = np.exp(1j*kz[layer]*np.array([depth-top, bottom-depth]))
    return kz[layer]*np.array([1., -1.]), field[layer]*phase[:, None]


def compensated_form(q, xyz, axes, tensor, volume=None):
    """Centered point sum minus the analytic complex rectangular-cell average."""
    # A bilinear dot keeps the sign and imaginary part of the depth rate.
    uniform = np.prod(np.sinc((q @ axes)/(2*np.pi)), axis=-1) if volume is None else volume(q)
    point = np.exp(-1j*q @ xyz.T)
    return (point - uniform[..., None]) @ tensor.reshape(len(tensor), 9)


def independent_paths(stack, energy, beam, rays, crystal, site_tensor, region, *, order=None, fault=None):
    layer = [item.name for item in stack.layers].index(region.layer)
    top, bottom = stack.interface_depth_A[layer-1:layer+1]
    axes = region.rotation @ crystal.cell_A
    xyz = (crystal.positions_A - crystal.cell_A.sum(axis=1)/2) @ region.rotation.T
    tensor = region.rotation @ site_tensor @ region.rotation.T
    domain = region.domain
    offsets = (np.array(list(product(*map(range, domain.repeats)))) @ domain.repeat_vectors_A.T
               + domain.origin_A) @ region.rotation.T
    centers = region.origin_A + offsets
    if fault == "missing_repeat_phase":
        centers = np.broadcast_to(region.origin_A, centers.shape)
    volume = None
    if order is not None:
        nodes, weights = np.polynomial.legendre.leggauss(order)
        cube = np.array(list(product(range(order), repeat=3)))
        cell = nodes[cube]/2 @ axes.T
        mass = (weights[cube]/2).prod(axis=1)

        def volume(q):
            return np.exp(-1j*q @ cell.T) @ mass
    incident = [boundary_modes(stack, energy, beam.k_in, name) for name in "sp"]
    reciprocal = [[boundary_modes(stack, energy, -ray, name) for name in "sp"] for ray in rays]
    k = 2*np.pi/wavelength_A(energy)
    qxy = k*(rays[:, :2] - beam.k_in[:2])
    result = np.zeros((len(rays), 2, 2, 2, 2), dtype=complex)
    for center in centers:
        incoming = [paths_at_center(mode, layer, top, bottom, -center[2]) for mode in incident]
        for ray, modes in enumerate(reciprocal):
            shift = np.exp(-1j*qxy[ray] @ center[:2])
            for a, mode in enumerate(modes):
                kr, reverse = paths_at_center(mode, layer, top, bottom, -center[2])
                if a == 0:
                    reverse = -reverse
                for b, (ki, forward) in enumerate(incoming):
                    q = np.empty((2, 2, 3), dtype=complex)
                    q[..., :2] = qxy[ray]
                    q[..., 2] = kr[:, None] + ki[None, :]
                    if fault == "conjugate_depth_rate":
                        q[..., 2] = q[..., 2].conj()
                    if fault == "double_subtraction":
                        volume = lambda v: 2*np.prod(np.sinc((v @ axes)/(2*np.pi)), axis=-1)
                    form = compensated_form(q, xyz, axes, tensor, volume).reshape(2, 2, 3, 3)
                    result[ray, a, b] += shift*np.einsum("ui,uvij,vj->uv", reverse, form, forward)
    return result


def signed_error(seen, reference):
    residual = seen-reference
    worst = np.unravel_index(abs(residual).argmax(), residual.shape)
    return dict(relative=float(abs(residual[worst]) / (abs(reference).max() or 1.)),
                index=list(map(int, worst)), real=float(residual[worst].real), imag=float(residual[worst].imag))


def candidate_audit(packet, backend):
    energy, crystal, optics, domain, vacuum, absorbing, *_ = fixture(packet)
    grain, site_factors, q100 = motif(crystal, energy, optics)
    site_tensor = site_factors*crystal.occupancy[:, None, None]
    axes = crystal.cell_A
    xyz = crystal.positions_A-axes.sum(axis=1)/2
    centered = compensated_form(np.zeros((1, 3)), xyz, axes, site_tensor)
    np.testing.assert_array_equal(centered, 0.)
    tiny = np.array([1e-10, -3e-11, 1.3e-10])
    first_order = (-1j*tiny @ xyz.T) @ site_tensor.reshape(len(xyz), -1)
    np.testing.assert_allclose(compensated_form(tiny[None], xyz, axes, site_tensor)[0],
                               first_order, atol=1e-15, rtol=1e-7)
    records = []
    for hkl in ([1, 0, 0], [0, 2, 0]):
        reciprocal = np.linalg.solve(axes.T, 2*np.pi*np.asarray(hkl))
        for sign in (-1, 1):
            q = sign*reciprocal
            np.testing.assert_allclose(compensated_form(q[None], xyz, axes, site_tensor)[0],
                                       np.exp(-1j*q @ xyz.T) @ site_tensor.reshape(len(xyz), -1),
                                       atol=2e-12, rtol=2e-13)
            incidence = 1.6 if sign > 0 else .8
            beam = Beam.grazing(incidence, "p")
            elevation = 2*np.arcsin(np.linalg.norm(q)*wavelength_A(energy)/(4*np.pi))-np.deg2rad(incidence)
            rays = np.array([[np.cos(elevation), -.003, np.sin(elevation)],
                             [np.cos(elevation+.002), .012, np.sin(elevation+.002)],
                             [1., -.002, .0098]])
            rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
            _, region = population(q100, energy, grain, site_factors, domain, 4, roll_origin_deg=13.)[
                0 if sign < 0 else 15
            ]
            for label, stack in (("vacuum", vacuum), ("absorbing", absorbing)):
                reference = independent_paths(stack, energy, beam, rays, crystal, site_tensor, region)
                ladder = []
                for order in (3, 5, 7, 9, 11, 13, 17, 21, 25, 29):
                    integrated = independent_paths(stack, energy, beam, rays, crystal, site_tensor, region,
                                                   order=order)
                    ladder.append(dict(order=order, **signed_error(integrated, reference)))
                    if len(ladder) > 2 and max(item["relative"] for item in ladder[-3:]) <= 5e-12:
                        break
                else:
                    raise ArithmeticError(f"real-space cell refinements exhausted for {hkl}, {sign}, {label}")
                ratios = {}
                for recipe in ("direct", "compact"):
                    solver = LayeredScattering(stack, energy, beam.k_in, rays, backend=backend, recipe=recipe)
                    observed = solver.backend.to_host(solver.jones(region, return_paths=True))
                    ratios[recipe] = signed_error(observed, integrated)
                    assert ratios[recipe]["relative"] < 1e-10, ratios[recipe]
                faults = {}
                for fault in ("double_subtraction", "conjugate_depth_rate", "missing_repeat_phase"):
                    if label == "vacuum" and fault == "conjugate_depth_rate":
                        continue
                    mutated = independent_paths(stack, energy, beam, rays, crystal, site_tensor, region, fault=fault)
                    faults[fault] = signed_error(mutated, reference)
                    assert faults[fault]["relative"] > 1e-10, (label, fault, faults)
                records.append(dict(hkl=hkl, sign=sign, incidence_deg=incidence, propagation=label, quadrature=ladder,
                                    path_errors=ratios, detected_mutations=faults))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=("numpy", "cupy"), default="numpy")
    parser.add_argument("--candidate", action="store_true", help="check exact public paths and independent refinements")
    args = parser.parse_args()
    args.output.mkdir()
    if args.candidate:
        evidence = candidate_audit(args.packet, args.backend)
        (args.output/"comparison.json").write_text(json.dumps(evidence, indent=2, allow_nan=False)+"\n")
        print("Independent cell path cases", len(evidence))
        return
    energy, crystal, optics, domain, vacuum, stack, _, panel = fixture(args.packet)
    q100 = 2*np.pi*np.linalg.norm(np.linalg.inv(crystal.cell_A)[0])
    site_tensor = site_response(crystal, energy, optics, q100)*crystal.occupancy[:, None, None]
    xyz = crystal.positions_A - crystal.cell_A.sum(axis=1)/2
    np.testing.assert_array_equal(compensated_form(np.zeros((1, 3)), xyz, crystal.cell_A, site_tensor), 0.)
    q = np.array([[.21, -.04, .17+.003j], [0, 0, 0], np.linalg.solve(crystal.cell_A.T, [2*np.pi, 0, 0])])
    g, w = np.polynomial.legendre.leggauss(27)
    points = np.array(list(product(range(len(g)), repeat=3)))
    cell_sites = (g[points]/2) @ crystal.cell_A.T
    measure = (w[points]/2).prod(axis=1)
    direct = np.exp(-1j*q @ xyz.T) @ site_tensor.reshape(-1, 9)
    direct -= (np.exp(-1j*q @ cell_sites.T) @ measure)[:, None]*site_tensor.reshape(-1, 9).sum(axis=0)
    analytic = compensated_form(q, xyz, crystal.cell_A, site_tensor)
    np.testing.assert_allclose(analytic, direct, rtol=3e-12, atol=3e-12)

    records = []
    for incidence in (0.8, 1.6):
        beam = Beam.grazing(incidence, "p")
        geom = panel.geometry(beam, [energy])
        rays = geom.k_out_unit.values[[4, 7, 8, 11], [12, 8, 9, 16]]
        for label, layers in (("vacuum", vacuum), ("absorbing", stack)):
            for order in (4, 8, 10):
                grain, contrast, _ = motif(crystal, energy, optics, order)
                poses = population(q100, energy, grain, contrast, domain, 4, roll_origin_deg=13.)
                for pick in (0, 5, 11, 23):
                    region = poses[pick][1]
                    exact = independent_paths(layers, energy, beam, rays, crystal, site_tensor, region)
                    solver = LayeredScattering(layers, energy, beam.k_in, rays, backend=args.backend, recipe="compact")
                    measured = solver.backend.to_host(solver.jones(region, return_paths=True))
                    error = measured-exact
                    scaled = abs(error).max()/max(1., abs(exact).max())
                    records.append(dict(incidence_deg=incidence, propagation=label, background_order=order,
                                        pose=pick, amplitude_max=float(abs(exact).max()), error_max=float(abs(error).max()),
                                        scaled_error=float(scaled), delta_real=error.real.tolist(), delta_imag=error.imag.tolist()))
                    if order == 10:
                        assert scaled < 1e-5, (incidence, label, pick, scaled)
    (args.output / "comparison.json").write_text(json.dumps(records, indent=2) + "\n")
    print("maximum complex spatial quadrature discrepancy", abs(direct-analytic).max())
    for order in (4, 8, 10):
        print(order, max(row["scaled_error"] for row in records if row["background_order"] == order))


if __name__ == "__main__":
    main()
