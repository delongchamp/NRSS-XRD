"""Explicit optical edits, checked quadrature proposals and angular Gram trials."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from NRSS_XRD import Beam, FiniteDomain, LayeredScattering, LatticeMomentCache
from check_p3ht_dwba import fixture, layer_optics
from check_p3ht_textured import region_at, shaped, spin_grid, tensor_setup
from scipy.spatial.transform import Rotation


def signals(plan, contrast, angles, weights, common):
    edited = plan.with_response(contrast)
    try:
        result = edited.run(angles, weights=weights, return_paths=True, **common)
        xp = plan.backend.xp
        with plan.backend.context():
            inc, rev = plan._channels(plan.plan, common.get("fields"), common.get("coherency"), common.get("analyzer_basis"))
            return xp.einsum("rcb,rmba,eka->rmcek", rev, result.paths.sum(axis=(-1, -2)), inc)
    finally:
        edited.release()


def angular_gram(plan, base, edits, angles, weights, common):
    # The zero-edit response carries the constant scattering and elastic terms.
    xp = plan.backend.xp
    with plan.backend.context():
        constant = signals(plan, base, angles, weights, common)
        basis = xp.stack([constant, *(signals(plan, base+edit, angles, weights, common)-constant for edit in edits)], axis=-1)
        gram = xp.einsum("rmceki,rmcekj,m->rceij", basis.conj(), basis, xp.asarray(weights), optimize=True)
        host = plan.backend.to_host(gram)
    metric = abs(host).max()
    np.testing.assert_allclose(host, host.swapaxes(-1, -2).conj(), rtol=0., atol=2e-13*metric)
    assert np.linalg.eigvalsh(host).min() >= -2e-13*metric
    return gram


def setup(packet, backend, energy, rays_count, repeats, cache):
    _, crystal, _, _, _, _, _, _ = fixture(packet)
    stack, _, _ = layer_optics(packet, energy)
    grain, contrast, q0, elastic = tensor_setup(packet, crystal, energy, 8)
    beam = Beam.grazing(1.6, "s")
    s, p = beam.polarization, np.cross(beam.k_in, beam.polarization)
    outgoing_parameter = np.linspace(.251, .352, rays_count)
    y = .009 + .033*np.sin(outgoing_parameter*29.)
    rays = np.column_stack((np.sqrt(1-y*y-outgoing_parameter**2), y, outgoing_parameter))
    repeats_domain = FiniteDomain((repeats, 1, 1), crystal.cell_A[:,:], origin_A=(1-repeats)*crystal.cell_A[:, 0]/2)
    rotation = Rotation.from_euler("yx", [-1.72, .21]).as_matrix()
    # The repeat axis is near the surface normal. Reduce its z component
    # for the long narrow support so the full object stays in the film.
    if repeats == 96:
        vectors = crystal.cell_A.copy()
        a = vectors[:, 0]
        lab = rotation @ a
        lab[2] *= .23
        vectors[:, 0] = rotation.T @ lab
        repeats_domain = FiniteDomain((repeats, 1, 1), vectors, origin_A=(1-repeats)*vectors[:, 0]/2)
    region = region_at(grain, contrast, repeats_domain, rotation, 500.)
    solver = LayeredScattering(stack, energy, beam.k_in, rays, backend=backend, recipe="compact")
    plan = solver.prepare_azimuth(region, elastic_terms=elastic, elastic_reference_Ainv=q0, lattice_cache=cache)
    a = np.array([[.38+.03j, .22-.08j, -.17j], [.22-.08j, -.19+.07j, .14],
                  [-.17j, .14, .47-.21j]])
    b = np.array([[.1-.2j, -.16+.11j, .33], [-.16+.11j, .21-.07j, .04j], [.33, .04j, -.09-.23j]])
    frame = Rotation.from_euler("xyz", [.34, -.21, .66]).as_matrix()
    sulfur = elastic["S"]
    edits = (sulfur[:, None, None]*a, sulfur[:, None, None]*(frame @ b @ frame.T))
    fields = dict(fields=np.asarray([s, p, .6*s+.8j*p]), analyzer_basis=np.array([0., 1., .27]))
    mixed = dict(coherency=[.71*np.outer(s, s) + .29*np.outer(.6*s+.8j*p, .6*s-.8j*p)],
                 analyzer_basis=np.array([0., 1., .27]))
    return plan, contrast, edits, fields, mixed


def timed_sequence(plan, contrast, edits, common, length):
    angle, weights = spin_grid(57, .193, shaped)
    native = plan.backend
    xp = native.xp
    rng = np.random.default_rng(672413)
    coefficients = np.column_stack([np.ones(length), rng.uniform(-1.2, 1.2, (length, 2))])
    started = perf_counter()
    gram = angular_gram(plan, contrast, edits, angle, weights, common)
    prep = perf_counter()-started
    with native.context():
        coeff = xp.asarray(coefficients)
        start = perf_counter()
        batched = native.to_host(xp.einsum("ti,rceij,tj->trce", coeff, gram, coeff).real)
        native.synchronize()
        batch = perf_counter()-start
    ordinary, walls = [], []
    prefixes = {1, 2, 4, 8, 16, 32, 64, 128}
    timing = []
    start = perf_counter()
    for i, row in enumerate(coefficients):
        t0 = perf_counter()
        edited = plan.with_response(contrast + row[1]*edits[0] + row[2]*edits[1])
        try:
            ordinary.append(native.to_host(edited.run(angle, weights=weights, **common).power))
            native.synchronize()
        finally:
            edited.release()
        walls.append(perf_counter()-t0)
        if i+1 in prefixes:
            timing.append(dict(edits=i+1, direct_total_s=perf_counter()-start))
    with native.context():
        for row in timing:
            n = row["edits"]
            t0 = perf_counter()
            product = coeff[:n] @ gram.transpose(3, 4, 0, 1, 2).reshape(3, -1)
            native.to_host(xp.einsum("tirce,ti->trce", product.reshape(n, 3, *gram.shape[:3]), coeff[:n]).real)
            native.synchronize()
            row["gram_total_s"] = prep + perf_counter()-t0
    difference = batched-np.asarray(ordinary)
    reference = np.asarray(ordinary)
    np.testing.assert_allclose(batched, reference, rtol=4e-10, atol=2e-11)
    return {
        "edits": length, "rays": len(plan.plan.valid), "prefixes": timing, "gram_setup_s": prep,
        "gram_full_batch_s": batch, "direct_wall_s": walls,
        "coefficients": coefficients.tolist(), "signed_residuals_e2": difference.tolist(),
        "combined_peak_error": float(abs(difference).max()/reference.max()),
    }


def continuous(plan, contrast, edits, common, narrow):
    native = plan.backend
    snapshot = plan.prepare_quadrature(shaped, density_bandwidth=2, positional_tolerance=1e-6,
                                       max_nodes=2201 if narrow else 1103, **common)
    results = []
    for weights in ((.83, -.12), (-.17, .67), (1e-8, -1e-8)):
        edited_contrast = contrast + weights[0]*edits[0] + weights[1]*edits[1]
        result = snapshot.revalidate_response(edited_contrast, texture=shaped,
                                               probe_counts=[809, 1283] if narrow else None)
        comparison = plan.with_response(edited_contrast)
        try:
            reference = comparison.average(
                shaped, density_bandwidth=2, positional_tolerance=4e-7, start_rad=.152,
                max_nodes=2603 if narrow else 1103, **common,
            )
        finally:
            comparison.release()
        data = native.to_host(reference.power)
        residual = native.to_host(result.power)-data
        scaled = abs(residual).max(axis=0)/data.max(axis=0)
        assert np.max(scaled) <= 1.5e-6
        results.append(dict(coefficients=list(weights), response=result.diagnostics,
                            signed_residuals_e2=residual.tolist(), shifted_scaled_error=scaled.tolist()))
    return results


def near_null(plan, base, edits, common):
    angle = np.array([.291])
    weights = np.ones(1)
    host = plan.backend.to_host
    constant = host(signals(plan, base, angle, weights, common))
    delta = np.stack([host(signals(plan, base+edit, angle, weights, common))-constant for edit in edits], axis=-1)
    matrix = np.stack((delta.real, delta.imag), axis=-2)
    determinants = np.linalg.det(matrix)
    where = np.unravel_index(abs(determinants).argmax(), determinants.shape)
    reference = constant[where]
    coeff = np.linalg.solve(matrix[where], -np.array([reference.real, reference.imag]))
    adjusted = base+coeff[0]*edits[0]+coeff[1]*edits[1]
    remaining = host(signals(plan, adjusted, angle, weights, common))[where]
    scale = float(abs(constant).max())
    assert abs(reference) > 1e-4*scale and abs(remaining) < 2e-12*scale
    edited = plan.with_response(adjusted)
    try:
        direct = host(edited.run(angle, weights=weights, **common).power)
    finally:
        edited.release()
    gram = host(angular_gram(plan, base, edits, angle, weights, common))
    vector = np.r_[1., coeff]
    rescued = np.einsum("i,rceij,j->rce", vector, gram, vector).real
    np.testing.assert_allclose(rescued, direct, atol=2e-12*direct.max(), rtol=4e-11)
    return dict(index=list(map(int, where)), coefficients=coeff.tolist(), prior_abs_e=float(abs(reference)),
                remaining_abs_e=float(abs(remaining)), peak_abs_e=scale,
                gram_signed_residual_e2=(rescued-direct).tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--backend", choices=("numpy", "cupy"), default="numpy")
    p.add_argument("--narrow", action="store_true")
    args = p.parse_args()
    args.output.mkdir()
    with LatticeMomentCache(16*2**20) as cache:
        if not args.narrow:
            for energy, rays, n in ((2477.6, 65, 16), (2476., 5, 128)):
                plan, contrast, edits, pure, mixed = setup(args.packet, args.backend, energy, rays, 24, cache)
                (args.output/f"edits-{rays}.json").write_text(json.dumps(
                    timed_sequence(plan, contrast, edits, pure if rays == 65 else mixed, n), indent=2, allow_nan=False,
                )+"\n")
                plan.release()
                print(rays, n, "finite optical edits verified", flush=True)
        plan, contrast, edits, pure, _ = setup(args.packet, args.backend, 2477.6, 11, 96 if args.narrow else 24, cache)
        result = continuous(plan, contrast, edits, pure, args.narrow)
        (args.output/"continuum-edits.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
        (args.output/"near-null.json").write_text(json.dumps(
            near_null(plan, contrast, edits, pure), indent=2, allow_nan=False)+"\n")
        plan.release()
        print("continuous optical edits verified", [(x["coefficients"], x["response"]["proposal_accepted"]) for x in result])


if __name__ == "__main__":
    main()
