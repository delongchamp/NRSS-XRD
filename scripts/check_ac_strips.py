"""Compute matched Dudenko center maps and physical aperture geometry."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import file_digest
import json
from multiprocessing import current_process
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from NRSS_XRD import (
    Beam, DetectorPanel, DetectorResponse, LayeredPowder, LayeredScattering, OOPConvergence, OOPConvergenceError,
    RadialAperture, ScatteringRegion, Texture, layered_depth_powder,
)
from NRSS_XRD.conventions import wavelength_A
from NRSS_XRD.instrument import apply_scan_response
from NRSS_XRD.oop import _blocked_paths, _form, _orient
from NRSS_XRD.pixel_integral import _footprint, _sample_pixel
from NRSS_XRD.qualification import installed_wheel_digest, package_code_digest
from check_p3ht_dwba import fixture, motif_cell
from check_p3ht_textured import DEPTHS, DEPTH_WEIGHTS, ENERGIES, tensor_setup
from check_spectral_screen import setup
from qualify_cv import host_peak_rss


def experiment(packet, pitch, hkl):
    energy, crystal, _, domain, *_ = fixture(packet)
    stack = setup(packet, pitch, 5, 1, 4).stack
    q_vectors = 2*np.pi*np.asarray([[1., 0., 0.], [0., 2., 0.]]) @ np.linalg.inv(crystal.cell_A)
    q_values = np.linalg.norm(q_vectors, axis=1)
    q = q_values[hkl]
    beam0 = Beam.grazing(1.6, "s")
    s, p = beam0.polarization, np.cross(beam0.k_in, beam0.polarization)
    fields = np.asarray([s, p, .6*s+.8j*p])
    beam = Beam(beam0.k_in, fields=fields)
    exit_angle = 2*np.arcsin(q*wavelength_A(energy)/(4*np.pi))-np.deg2rad(1.6)
    direction = np.array([np.cos(exit_angle), 0., np.sin(exit_angle)])
    nv = 103 if pitch == .172 else 233
    reference = np.array([145., 0., 145*np.tan(exit_angle)]) if hkl == 0 else 145*direction
    axis_v = np.array([0., 0., 1.]) if hkl == 0 else np.array([-direction[2], 0., direction[0]])
    panel = DetectorPanel((nv, 17), reference, (pitch, pitch), u_hat=(0., 1., 0.), v_hat=axis_v)
    bounds = (q-(.047 if hkl == 0 else .035), q+(.047 if hkl == 0 else .035))
    fixed = RadialAperture(bounds, reference_energy_eV=energy, reference_k_in=beam.k_in)
    moving = RadialAperture(bounds)
    geometry = panel.geometry(beam, ENERGIES)
    rays = geometry.k_out_unit.values.reshape(-1, 3)
    np.testing.assert_allclose(rays[(nv//2)*17+8], direction, atol=5e-15, rtol=0.)
    q_xyz = geometry.q_lab_xyz.values
    expected = (rays-beam.k_in)*2*np.pi/wavelength_A(energy)
    np.testing.assert_allclose(q_xyz[1].reshape(-1, 3), expected, rtol=0., atol=3e-15)
    assert (rays[:, 2] > 0.).all()
    all_apertures = [(fixed.prepare(panel, beam, value), moving.prepare(panel, beam, value)) for value in ENERGIES]
    changed = [int((a.center_selected != b.center_selected).sum()) for a, b in all_apertures]
    if hkl == 0:
        assert changed[0] == (22 if pitch == .172 else 15)
    for pair in all_apertures:
        for item in pair:
            assert np.any((item.accepted_fraction > 0) & (item.accepted_fraction < 1-1e-10))
            assert np.any(item.accepted_fraction == 0.)
    charts = Texture.from_inverse_poles(q_vectors, roll_deg=[0.], crystal_datum=(0., 0., 1.)).rotations
    return dict(packet=packet, crystal=crystal, domain=domain, stack=stack, beam=beam, rays=rays, panel=panel,
                geometry=geometry, apertures=all_apertures, charts=charts, changed=changed,
                aperture_definitions=(fixed, moving),
                q_nominal=float(q), exit_deg=float(np.rad2deg(exit_angle)), bounds=bounds)


def compute(model, rays, orders, backend, mode, depth, slot, *, challenge):
    reference = model["regions"][mode, depth, slot]
    energy = model["energies"][slot]
    request = LayeredPowder(model["stack"], [energy], model["beam"], rays, reference,
                            backend=backend, pole_block=model["pole_block"], workspace_bytes=model["workspace"])
    settings = OOPConvergence(48., orders, gamma_shift=.317, spin_shift=.173)
    params = np.array([[16., 0., 0.]])
    fields = dict(fields=model["beam"].fields([0.]))
    if challenge:
        outcome = request.run_continuous(settings, params, recipe="oop_blocked", **fields)
    else:
        rule = settings.rules()[0][1]
        outcome = request.run(rule, rule.density_weights(*params.T), recipe="oop_blocked", **fields)
    return outcome.power[0, 0], outcome.diagnostics


def inputs(model, pole_block, workspace):
    crystal, packet = model["crystal"], model["packet"]
    energies, inverse = np.unique(ENERGIES, return_inverse=True)
    regions = {}
    for slot, energy in enumerate(energies):
        grain, contrast, q0, elastic = tensor_setup(packet, crystal, energy)
        cell = motif_cell(grain)
        for mode, chart in enumerate(model["charts"]):
            for depth, value in enumerate(DEPTHS):
                regions[mode, depth, slot] = ScatteringRegion.from_crystal(
                    "P3HT", grain, contrast, domain=model["domain"], origin_A=(0., 0., -value), rotation=chart,
                    uniform_cell=cell, elastic_terms=elastic, elastic_reference_Ainv=q0,
                )
    return dict(regions=regions, energies=energies, energy_indices=inverse, stack=model["stack"],
                beam=model["beam"], pole_block=pole_block, workspace=workspace)


def depth_mixture(model, rays, rule, backend, mode, slot, *, method=None):
    """Share the path contraction across translated grains in one homogeneous film."""
    region = model["regions"][mode, 1, slot]
    reference_depth = -region.origin_A[2]
    offsets = [float(depth-reference_depth) for depth in DEPTHS]
    stack, beam = model["stack"], model["beam"]
    plan = LayeredScattering(stack, model["energies"][slot], beam.k_in, rays, backend=backend,
                             trial_workspace_bytes=model["workspace"])
    if method is not None:
        _, mixture, diagnostics = layered_depth_powder(
            plan, region, rule, DEPTHS, DEPTH_WEIGHTS, fields=beam.fields([0.]),
            pole_block=model["pole_block"], method=method,
        )
        return mixture, diagnostics
    weights = rule.density_weights([16.], [0.], [0.])[0]
    basis = plan.incoming_basis
    fields = beam.fields([0.]) @ basis.T
    density = fields[..., None]*fields[:, None, :].conj()
    layer = tuple(item.name for item in stack.layers).index(region.layer)
    xp = plan.backend.xp
    per_pole = 16*len(rays)*(256*region.motif_size + (64+2*region.motif_size)*len(rule.spin_rad))
    width = min(model["pole_block"], model["workspace"]//per_pole)
    if width < 1:
        raise MemoryError("strip workspace cannot accommodate one pole for this ray tile")
    # Verify the extreme translations under the same finite pose support.
    for depth in (0, len(DEPTHS)-1):
        for pose in rule.rotations:
            _orient(model["regions"][mode, depth, slot], pose)._cell_geometry(stack)
    with plan.backend.context():
        sign = xp.asarray([1., -1.])
        incoming = xp.stack([item.depth_wave_number_Ainv[..., layer] for item in plan._modes_in])
        reverse = xp.stack([item.depth_wave_number_Ainv[:, layer] for item in plan._modes_rev], axis=1)
        rates = (reverse[:, :, None, None, None]*sign[None, None, None, :, None]
                 + incoming[None, None, :, None, None]*sign[None, None, None, None, :])
        transforms = [xp.exp(1j*rates*offset) for offset in offsets]
        native_density = xp.asarray(density)
        answer = xp.zeros((len(rays), 2, len(fields)), dtype=xp.complex128)
        for start in range(0, len(rule.poles), width):
            piece = slice(start, start+width)
            paths = _blocked_paths(plan, (region,), rule.rotations[piece], rule.spin_rad)
            combined = _form(plan, paths, None)*DEPTH_WEIGHTS[1]
            for depth in (0, len(DEPTHS)-1):
                combined += _form(plan, paths*transforms[depth], None)*DEPTH_WEIGHTS[depth]
            answer += xp.einsum("p,praji,sij->ras", xp.asarray(weights[piece]), combined, native_density)
        power = plan.backend.to_host(answer)
    maximum = np.max(abs(power.real))
    if np.max(abs(power.imag)) > 1e-11*max(maximum, 1e-300):
        raise ArithmeticError("nonreal power in strip depth mixture")
    return np.maximum(power.real, 0.), dict(executed="oop_blocked", effective_pole_block=width,
                                          poles=len(rule.poles), spins=len(rule.spin_rad), depths_A=list(DEPTHS),
                                          shared_depth_evaluations=len(rule.poles)*len(rule.spin_rad)*len(rays))


def pilot(model, physical, backend, orders, out):
    rays = model["rays"]
    center = len(rays)//2
    aperture = model["apertures"][1][1]
    boundary = np.flatnonzero((aperture.accepted_fraction > 0) & (aperture.accepted_fraction < .999999))[0]
    near_critical = np.array([[np.cos(.009), 0., np.sin(.009)]])
    records = []
    for label, trial in (("interior", rays[center:center+1]), ("boundary", rays[boundary:boundary+1]),
                         ("near critical", near_critical)):
        for mode in range(2):
            start = perf_counter()
            try:
                value, diagnostic = compute(physical, trial, orders, backend, mode, 1, 1, challenge=True)
            except OOPConvergenceError as error:
                value = None
                diagnostic = {"state": "angular budget exhausted", "reason": str(error)}
            records.append(dict(location=label, rotation_chart=mode, wall_seconds=perf_counter()-start,
                                power=None if value is None else value.tolist(), diagnostics=diagnostic))
            print(records[-1]["location"], mode, records[-1]["wall_seconds"],
                  diagnostic.get("reason", diagnostic.get("angular_residuals")), flush=True)
            out.write_text(json.dumps(records, indent=2, allow_nan=False)+"\n")


def response_maps(integrals, support):
    import xarray as xr
    from scipy.signal import convolve

    detector = DetectorResponse(psf=[[0., .02, 0.], [.07, .78, .07], [0., .02, 0.]], efficiency=.91,
                                throughput=.89, readout_background=.015, counts_per_photon_electron2_sr=.02)
    photons = 1e6*np.array([1., 1.25, .9, 1.25])[:, None]
    dose = SimpleNamespace(intercepted_weight=xr.DataArray(photons, dims=("scan", "node"), attrs={"units": "photons"}))
    selected = []
    for aperture in range(2):
        amplitude = integrals[:, aperture]
        source = support[:, aperture]
        nv, nu = source.shape[-2:]
        data = xr.Dataset({
            "node_computed": (("scan", "node", "v", "u"), source[:, None]),
            "node_planned_support": (("scan", "node", "v", "u"), source[:, None]),
            "I_node_analyzed_integral_computed": (("scan", "node", "v", "u", "analyzer", "incident"), amplitude[:, None]),
            "detector_active": (("v", "u"), np.ones((nv, nu), bool)),
            "reporting_roi": (("v", "u"), np.ones((nv, nu), bool)),
        })
        apply_scan_response(data, detector, dose)
        kernel = detector.psf[None, :, :, None, None]
        independent = convolve(np.where(source[..., None, None], amplitude, 0.), kernel, mode="same", method="direct")
        independent *= .91*.89*.02*photons[..., None, None, None]
        valid = data.node_readout_valid[:, 0].values
        independent = np.where(valid[..., None, None], independent, np.nan)
        np.testing.assert_allclose(data.I_detector_signal, independent, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(data.I_detector, independent+.015, atol=1e-12, rtol=1e-12)
        selected.append((data.I_detector_signal.values, data.I_detector.values, valid))
    return tuple(np.stack(values, axis=1) for values in zip(*selected, strict=True))


def aperture_probe(model, physical, args):
    """Compare actual conic and interior integrals on stratified peak tiles."""
    beam, panel, geometry = model["beam"], model["panel"], model["geometry"]
    axes = np.stack([panel.u_hat, panel.v_hat])
    distance = np.cross(*axes) @ panel.reference_xyz_mm
    positions = geometry.position_xyz_mm.values
    fixed, moving = model["aperture_definitions"]
    rows = []
    slot = 0
    for name, aperture in zip(("fixed", "moving"), (fixed, moving), strict=True):
        energy = physical["energies"][slot]
        nominal = aperture.prepare(panel, beam, energy)
        start = perf_counter()
        for _ in range(6):
            cached = aperture.prepare(panel, beam, energy)
        cached_seconds = (perf_counter()-start)/6
        aperture.release()
        start = perf_counter()
        exact = aperture.prepare(panel, beam, energy)
        fresh_seconds = perf_counter()-start
        np.testing.assert_array_equal(exact.accepted_solid_angle_sr, cached.accepted_solid_angle_sr)
        np.testing.assert_array_equal(exact.accepted_solid_angle_sr, nominal.accepted_solid_angle_sr)
        fractions = exact.accepted_fraction
        coordinates = np.argwhere((fractions > 0.) & (fractions < .95))
        center = np.array(panel.shape)//2
        pixels = [tuple(coordinates[np.argmin(coordinates[:, 0])]), tuple(coordinates[np.argmax(coordinates[:, 0])]),
                  tuple(center), tuple(center+[2, 0])]
        orders = tuple(args.orders)
        rule = OOPConvergence(48., orders, gamma_shift=.317, spin_shift=.173).rules()[0][1]

        def samples(pixel, order):
            point = positions[pixel]
            triangles, _, _ = _footprint(point, axes, panel.pitch_mm)
            return _sample_pixel(point, axes, panel.pitch_mm, triangles, order, distance, (1, 1), exact._boundary.get(pixel))

        def solve(rays):
            blocks = np.array_split(rays, max(1, int(np.ceil(len(rays)/args.ray_block))))
            return np.concatenate([
                sum(mass*depth_mixture(physical, block, rule, args.backend, mode, slot)[0]
                    for mode, mass in enumerate((.6, .4))) for block in blocks
            ])

        results = []
        for order in (3, 5, 9, 17):
            sample_sets = [samples(pixel, order) for pixel in pixels]
            start = perf_counter()
            arrays = [solve(rays) for rays, _ in sample_sets]
            unbatched = perf_counter()-start
            start = perf_counter()
            flat = solve(np.concatenate([rays for rays, _ in sample_sets]))
            batched = perf_counter()-start
            q_integrals, angular_errors, integral_delta = [], [], []
            offset = 0
            for pixel, truth, (rays, measure) in zip(pixels, arrays, sample_sets, strict=True):
                seen = flat[offset:offset+len(rays)]
                offset += len(rays)
                np.testing.assert_allclose(seen, truth, rtol=1e-10, atol=1e-13)
                q_integrals.append(np.einsum("r,rai->ai", measure, seen))
                angular_errors.append(float(measure.sum()-exact.accepted_solid_angle_sr[pixel]))
            for i, (_, measure) in enumerate(sample_sets):
                integral_delta.append(q_integrals[i]-np.einsum("r,rai->ai", measure, arrays[i]))
            results.append(dict(pixel_order=order, integrals=np.asarray(q_integrals).tolist(),
                                geometry_residual_sr=angular_errors, unbatched_seconds=unbatched, batched_seconds=batched,
                                signed_batch_error=np.asarray(integral_delta).tolist(),
                                accepted_samples=[len(val[0]) for val in sample_sets]))
            rows.append(dict(aperture=name, energy_eV=float(energy), pixels=[list(map(int, p)) for p in pixels],
                             fresh_seconds=fresh_seconds, cached_seconds=cached_seconds, **results[-1]))
            (args.output/"aperture.json").write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")
            if len(results) >= 3:
                a, b, c = (np.asarray(row["integrals"]) for row in results[-3:])
                scale = np.maximum(abs(c), 1e-24)
                if max(np.max(abs(c-b)/scale), np.max(abs(b-a)/scale)) <= 1e-8:
                    break
        else:
            raise ArithmeticError(f"{name} aperture integral exhausted the stratified pixel budget")


def init_worker(model, args, cores):
    global WORK
    WORK = model, args
    if cores:
        n = current_process()._identity[-1]-1
        os.sched_setaffinity(0, {cores[n % len(cores)]})


def tile(indices):
    model, args = WORK
    begin, end = indices[0], indices[-1]+1
    receipt = args.output/f"tile-{begin:05d}-{end:05d}.npz"
    if receipt.exists():
        return receipt
    started = perf_counter()
    rays = model["rays"][indices]
    result = np.empty((2, len(model["energies"]), len(rays), 2, 3))
    work = []
    rules = [OOPConvergence(48., tuple(orders), gamma_shift=.317, spin_shift=.173).rules()[0][1]
             for orders in (args.orders, args.secondary_orders or args.orders)]
    for mode in range(2):
        for slot in range(len(model["energies"])):
            if args.challenge_tiles:
                total = 0.
                for depth, mass in enumerate(DEPTH_WEIGHTS):
                    orders = args.secondary_orders if mode and args.secondary_orders else args.orders
                    value, diag = compute(model, rays, tuple(orders), args.backend, mode, depth, slot,
                                          challenge=True)
                    total += mass*value
                    work.append(dict(mode=mode, slot=slot, depth=depth, diagnostics=diag))
            else:
                total, diag = depth_mixture(model, rays, rules[mode], args.backend, mode, slot,
                                            method=getattr(args, "pose_method", None))
                work.append(dict(mode=mode, slot=slot, diagnostics=diag))
            result[mode, slot] = total
    tmp = receipt.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, indices=indices, power=result[:, model["energy_indices"]],
                        details=json.dumps(work, allow_nan=False), wall=perf_counter()-started,
                        affinity=sorted(os.sched_getaffinity(0)), pid=os.getpid(), host_peak_rss_bytes=host_peak_rss())
    tmp.replace(receipt)
    print(args.backend, begin, end, "seconds", round(perf_counter()-started, 3), flush=True)
    return receipt


def full(model, physical, args):
    begin = perf_counter()
    physical["rays"] = model["rays"]
    indices = np.arange(len(model["rays"]))
    if args.stratified:
        indices = np.linspace(0, len(indices)-1, args.stratified).round().astype(int)
    jobs = [indices[first:first+args.ray_block] for first in range(0, len(indices), args.ray_block)]
    resumed = sum((args.output/f"tile-{group[0]:05d}-{group[-1]+1:05d}.npz").exists() for group in jobs)
    if args.workers > 1:
        pool_type, affinity = (ThreadPoolExecutor, None) if args.threads else (ProcessPoolExecutor, args.cores)
        with pool_type(args.workers, initializer=init_worker, initargs=(physical, args, affinity)) as pool:
            receipts = list(pool.map(tile, jobs))
    else:
        init_worker(physical, args, None)
        receipts = list(map(tile, jobs))
    modes, worker_peaks = [], {}
    for receipt, expected in zip(receipts, jobs, strict=True):
        with np.load(receipt, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["indices"], expected)
            modes.append(data["power"])
            pid, peak = int(data["pid"]), int(data["host_peak_rss_bytes"])
            worker_peaks[pid] = max(peak, worker_peaks.get(pid, 0))
    modes = np.concatenate(modes, axis=2)
    elapsed = perf_counter()-begin
    if args.stratified:
        np.savez_compressed(args.output/"stratified.npz", indices=indices, modal_power=modes)
        (args.output/"report.json").write_text(json.dumps(dict(
            backend=args.backend, pitch_mm=args.pitch, reflection=args.reflection, orders=args.orders,
            wall_seconds=elapsed, workers=args.workers, threads=args.threads, selected_rays=indices.tolist(),
            individual_host_peaks_bytes=worker_peaks, summed_peak_upper_bound_bytes=sum(worker_peaks.values()),
            scope="stratified benchmark", tiles=[path.name for path in receipts],
        ), indent=2)+"\n")
        return
    modal = modes.reshape(2, len(ENERGIES), *model["panel"].shape, 2, 3)
    power = np.einsum("m,meruai->eruai", [.6, .4], modal)
    omega = np.asarray([[j.accepted_solid_angle_sr for j in pair] for pair in model["apertures"]])
    accepted = np.einsum("ekvu,evuai->ekai", omega, power)
    signal, measured, readout = response_maps(omega[..., None, None]*power[:, None], omega > 0)
    fit_signal = np.nansum(signal, axis=(2, 3))
    fit_measured = np.nansum(measured, axis=(2, 3))
    np.savez_compressed(args.output/"strips.npz", modal=modal, power=power, angular_fraction=omega,
                        center_weighted_integral=accepted, q_lab_Ainv=model["geometry"].q_lab_xyz.values,
                        readout_support=readout, signal_only_counts=signal, measured_counts=measured,
                        signal_area_counts=fit_signal, measured_area_counts=fit_measured)
    (args.output/"report.json").write_text(json.dumps(dict(
        backend=args.backend, pitch_mm=args.pitch, reflection=args.reflection, orders=args.orders,
        secondary_orders=args.secondary_orders,
        wall_seconds=perf_counter()-begin, workers=args.workers, threads=args.threads, energy_eV=ENERGIES,
        resumed_from_completed_tiles=int(resumed), visible_device=os.getenv("CUDA_VISIBLE_DEVICES"),
        ewald_center_exit_deg=model["exit_deg"], individual_host_peaks_bytes=worker_peaks,
        summed_peak_upper_bound_bytes=sum(worker_peaks.values()),
        q_center_Ainv=model["q_nominal"], radial_bounds_Ainv=list(model["bounds"]), changed_centers=model["changed"],
        reference_shape=model["panel"].shape, aperture_observable="fractional solid angle times center density",
        tiles=[path.name for path in receipts],
    ), indent=2)+"\n")


def frozen_request(args):
    def sha(path):
        with path.open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest()

    identity = {k: v for k, v in vars(args).items() if k not in {"output", "packet"}}
    identity.update(
        script_sha256=sha(Path(__file__)), wheel_sha256=installed_wheel_digest(),
        implementation=package_code_digest(), visible_device=os.getenv("CUDA_VISIBLE_DEVICES"),
        physical_inputs={name: sha(args.packet/name) for name in (
            "reference/mcneill/P3HT_Dudenko.cif", "reference/layer/optics.csv", "reference/gi/S_anomalous.csv",
        )},
    )
    payload = json.dumps(identity, indent=2, sort_keys=True, allow_nan=False)+"\n"
    path = args.output/"request.json"
    if path.exists():
        if path.read_text() != payload:
            raise ValueError("the resumed strip request differs from its frozen tiles")
    else:
        with path.open("x") as stream:
            stream.write(payload)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("packet", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--backend", choices=("numpy", "cupy"), required=True)
    ap.add_argument("--pitch", choices=(.172, .075), type=float, required=True)
    ap.add_argument("--reflection", choices=("100", "020"), required=True)
    ap.add_argument("--orders", nargs=3, type=int, default=(16, 32, 65))
    ap.add_argument("--secondary-orders", nargs=3, type=int)
    ap.add_argument("--ray-block", type=int, default=12)
    ap.add_argument("--pole-block", type=int, default=32)
    ap.add_argument("--workspace", type=int, default=1024**3)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--cores", nargs="+", type=int)
    ap.add_argument("--threads", action="store_true")
    ap.add_argument("--stratified", type=int, metavar="RAY_COUNT")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--aperture-probe", action="store_true")
    ap.add_argument("--challenge-tiles", action="store_true")
    ap.add_argument("--pose-method", choices=("dense_reference", "pose_reuse", "sparse_harmonics", "joint_strip"))
    args = ap.parse_args()
    if args.backend == "cupy" and args.workers != 1:
        ap.error("use one process per visible CUDA device")
    if args.workers > 1 and not args.threads and (args.cores is None or len(set(args.cores)) < args.workers):
        ap.error("pin each CPU worker to its own physical core")
    if args.stratified is not None and not 1 <= args.stratified <= (1751 if args.pitch == .172 else 3961):
        ap.error("stratified benchmark must fit the panel")
    args.output.mkdir(parents=True, exist_ok=True)
    frozen_request(args)
    model = experiment(args.packet, args.pitch, int(args.reflection == "020"))
    physical = inputs(model, args.pole_block, args.workspace)
    if args.pilot:
        pilot(model, physical, args.backend, tuple(args.orders), args.output/"pilot.json")
    elif args.aperture_probe:
        aperture_probe(model, physical, args)
    else:
        full(model, physical, args)


if __name__ == "__main__":
    main()
