"""Run synchronized scalar and joint DWBA screens on the tabulated Dudenko film."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from NRSS_XRD import (
    Beam, DetectorPanel, DetectorResponse, EnergySchedule, IlluminationSchedule, Layer, LayerStack, OpticalConstants,
    RadialAperture, ScatteringRegion, prepare_layered_scan,
)
from NRSS_XRD.backends import resolve_backend
from NRSS_XRD.conventions import wavelength_A
from check_layer_fields import data
from check_p3ht_dwba import fixture, motif, motif_cell
from check_p3ht_textured import DEPTHS, ENERGIES, shaped
from qualify_cv import host_peak_rss


def setup(packet, pitch, rays, poses, slots, *, order=None, shaped_density=False, pixels=False, offset=0.):
    e0, crystal, _, domain, *_ = fixture(packet)
    q0 = 2*np.pi*np.linalg.norm(np.linalg.inv(crystal.cell_A)[0])
    sv = Beam.grazing(1.6+offset, "s")
    s, p = sv.polarization, np.cross(sv.k_in, sv.polarization)
    field = np.array([s, p, .6*s+.8j*p, (s+1j*p)/np.sqrt(2)])
    rho = field[:, :, None]*field[:, None, :].conj()
    beam = Beam(sv.k_in, coherency=np.concatenate([rho, (.31*rho[3]+.69*rho[2])[None]]))
    target = 2*np.arcsin(q0*wavelength_A(e0)/(4*np.pi))-np.deg2rad(1.6)
    q = (np.cos(target)-np.cos(np.deg2rad(1.6)), 0., np.sin(target)+np.sin(np.deg2rad(1.6)))
    base = Rotation.from_euler("yx", [np.arctan2(q[0], q[2])-np.pi/2-.025, .23]).as_matrix()
    if slots == 4:
        energies = np.array(ENERGIES)
    elif slots == 1:
        energies = np.array([e0])
    else:
        energies = np.linspace(2476., 2478.2, slots)
        energies[1+np.argmin(abs(energies[1:-1]-e0))] = e0
    assert slots == 4 or len(np.unique(energies)) == slots
    if slots == 4:
        illumination = IlluminationSchedule(
            beam, EnergySchedule(energies), angular_offsets_rad=[[0., 0.], [2e-4, -3e-4]],
            joint_energy_offsets_eV=[0., .017], weights=[.37, .63],
        )
    else:
        illumination = IlluminationSchedule(beam, EnergySchedule(energies))
    bulk = data(packet/"reference/layer/optics.csv")
    sulfur = data(packet/"reference/gi/S_anomalous.csv")
    plane = bulk["delta_plane"]+1j*bulk["beta_plane"]
    normal = bulk["delta_normal"]+1j*bulk["beta_normal"]
    film = np.eye(3)[None]*np.column_stack((plane, plane, normal))[:, None, :]
    silicon = bulk["delta_Si"]+1j*bulk["beta_Si"]
    def optical(factors):
        return OpticalConstants(bulk["E_eV"], factors, scope="bulk", quantity="index_decrement")
    stack = LayerStack(Layer("air"), [Layer("P3HT", optical(film), thickness_nm=100.)], Layer("Si", optical(silicon)))
    elastic = {element: (np.asarray(crystal.elements) == element).astype(float) for element in ("C", "H", "S")}
    if order is not None:
        _, g = np.polynomial.legendre.leggauss(order)
        volume = np.einsum("i,j,k->ijk", g/2, g/2, g/2).ravel()
        occupied = {element: term*crystal.occupancy for element, term in elastic.items()}
        elastic = {element: np.r_[term, -term.sum()*volume] for element, term in occupied.items()}

    angles = 2*np.pi*(np.arange(poses)+.43)/poses
    spins = Rotation.from_rotvec(angles[:, None]*np.array([0., 0., 1.])).as_matrix()
    rotations = spins @ base
    weights = shaped(angles) if shaped_density else np.ones(poses)
    depths = np.take(DEPTHS, np.arange(poses) % len(DEPTHS))
    def members(energy):
        axis = sulfur["energy_eV"]
        if energy < axis[0] or energy > axis[-1]:
            raise ValueError("the tabulated sulfur donor must cover every node")
        values = {name: np.interp(energy, axis, sulfur[name]) for name in sulfur.dtype.names[1:]}
        grain, contrast, ref = motif(crystal, energy, values, order)
        return [ScatteringRegion.from_crystal("P3HT", grain, contrast, domain=domain, origin_A=(0,0,-depth),
                    rotation=rotation, elastic_terms=elastic, elastic_reference_Ainv=ref, uniform_cell=motif_cell(grain))
                for rotation, depth in zip(rotations, depths, strict=True)]

    cols = min(rays, 17)
    rows = (rays+cols-1)//cols
    selected = (np.arange(rows*cols).reshape(rows, cols) < rays)
    mask = np.zeros((rows, cols), dtype=bool)
    if rays > 5:
        mask.flat[-2] = True
    panel = DetectorPanel((rows, cols), [145., 0., 145*np.tan(target)], (pitch,pitch),
                          u_hat=(0,1,0), v_hat=(0,0,1), mask=mask)
    detector = DetectorResponse(psf=[[.08,.81,.08]], throughput=.93, readout_background=.003)
    return prepare_layered_scan(stack, illumination, panel, members, weights=weights, roi=selected,
                                pixel_integral=pixels, detector_response=detector if slots == 4 else None)


def stage(backend, plan, options, pairs, baseline="compact"):
    medium = resolve_backend(backend)
    observations = [None, None]
    durations = []
    for i in range(-2, pairs):
        row = [None, None]
        for arm in ((0, 1) if i % 2 == 0 else (1, 0)):
            kwargs = dict(recipe=baseline) if arm == 0 else dict(recipe="spectral_batch", **options)
            medium.synchronize()
            events = (medium.xp.cuda.Event(), medium.xp.cuda.Event()) if backend == "cupy" else None
            if events:
                events[0].record()
            start = perf_counter()
            item = plan.run(backend=backend, **kwargs)
            if events:
                events[1].record()
            medium.synchronize()
            seconds = perf_counter()-start
            event = None if events is None else medium.xp.cuda.get_elapsed_time(*events)
            observations[arm] = item
            row[arm] = (seconds, event)
        if i >= 0:
            durations.append(row)
    reference, candidate = observations
    checks = ("I_node_analyzed_integral", "q_lab_node_xyz", "node_valid", "coverage", "I_analyzed_integral")
    if "I_detector" in reference:
        checks = (*checks, "I_detector")
    signed = {}
    for key in checks:
        x, y = np.asarray(candidate[key]), np.asarray(reference[key])
        np.testing.assert_array_equal(np.isfinite(x), np.isfinite(y))
        if y.dtype == bool:
            np.testing.assert_array_equal(x, y)
            continue
        np.testing.assert_allclose(x, y, atol=1e-11, rtol=1e-8, err_msg=key)
        delta = np.where(np.isfinite(y), x-y, 0.)
        at = np.unravel_index(np.argmax(abs(delta)), delta.shape)
        signed[key] = dict(index=list(map(int, at)), difference=float(delta[at]), expected=float(np.nan_to_num(y[at])))
    return dict(options=options, baseline=baseline, signed_residuals=signed, times=durations,
                ratio=median(a[0]/b[0] for a,b in durations), host_peak_rss=host_peak_rss(),
                native_trace=json.loads(candidate.attrs["provenance_json"])["spectral_batch_trace"])


def compute(args):
    stages = {
        "quick": [(1,1,5), (4,4,5), (4,16,33), (4,37,65)],
        "sizes": [(1,1,5), (1,4,33), (1,16,65), (1,65,221), (1,129,513), (4,37,33), (4,37,65),
                  (9,65,221), (9,65,513), (17,129,65), (4,37,2049)],
        "width": [(33,4,65)],
        "pixels": [(4,4,5), (4,4,11)],
        "strip": [(1,1,1751), (1,1,3961)],
    }[args.series]
    configs = [(1,1,True), (1,4,True), (4,1,True), (4,4,True), (4,4,False)]
    if args.series == "width":
        configs = [(width,4,True) for width in (1,2,4,8,16,32)]
    elif args.series == "sizes":
        configs = [(4,4,True), (4,13,True)]
    elif args.series == "strip":
        configs = [(1,1,True)]
    columns = dict(backend=args.backend, physical_inputs={}, series=args.series, measurements=[])
    for file in ("reference/layer/optics.csv", "reference/gi/S_anomalous.csv", "reference/mcneill/P3HT_Dudenko.cif"):
        with (args.packet/file).open("rb") as stream:
            columns["physical_inputs"][file] = file_digest(stream, "sha256").hexdigest()
    for slots, poses, rays in stages:
        for pitch in args.pitch:
            start = perf_counter()
            plan = setup(args.packet, pitch, rays, poses, slots, order=args.motif_order, shaped_density=poses > 4,
                         pixels=args.series == "pixels")
            cold = perf_counter()-start
            for e, a, broadcast in configs:
                options = dict(energy_block=e, pose_block=a, broadcast_optics=broadcast, ray_block=64,
                               trial_workspace_bytes=64*2**20)
                for baseline in args.baseline:
                    row = dict(energies=plan.illumination.nodes_eV.tolist(), rays=rays, poses=poses, pitch=pitch,
                               motif_order=args.motif_order, preparation_seconds=cold,
                               **stage(args.backend, plan, options, args.pairs, baseline))
                    columns["measurements"].append(row)
                    args.output.write_text(json.dumps(columns, indent=2, allow_nan=False)+"\n")
                    print(args.backend, slots, poses, rays, pitch, e, a, broadcast, baseline, row["ratio"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=("numpy", "cupy"), required=True)
    parser.add_argument("--series", choices=("quick", "sizes", "width", "pixels", "strip"), default="quick")
    parser.add_argument("--motif-order", type=int, help="use the discrete uniform-cell control at this order")
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--baseline", choices=("direct", "compact"), action="append")
    parser.add_argument("--pitch", type=float, choices=(.172, .075), action="append")
    args = parser.parse_args()
    args.pitch = args.pitch or [.172, .075]
    args.baseline = args.baseline or ["compact"]
    compute(args)
