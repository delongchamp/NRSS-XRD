"""Capture synchronized SP2 development timings on disjoint physical inputs."""

import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.special import roots_legendre

from NRSS_XRD import Beam, DetectorPanel, Layer, LayerStack, OpticalConstants, ScatteringRegion, layered_pixel_integral
from NRSS_XRD.backends import get_backend_info, resolve_backend
from NRSS_XRD.qualification import installed_wheel_digest, package_code_digest
from NRSS_XRD.sp2_dispatch import array_identity
from check_spectral_screen import setup
from check_ac_strips import ENERGIES, experiment
from cuda_allocation_trace import DeviceTrace
from cuda_budget_device import compute_residency, device_memory, trace_charge
from qualification_sp2_cases import Workload, comparisons
from qualification_oop_cases import make_comparison
from qualify_cv import host_peak_rss


WINDOWS = ("CBOX","CGAU","CEXP","CDWB","CEDIT","CMIX")
ANGULAR = ("ANGLE","DEPTH","SPARSE","PACK")
LABELS = ("primary","held_out","sentinel")


def timed(operation, medium):
    xp = medium.xp
    timings = (xp.cuda.Event(), xp.cuda.Event()) if medium.name == "cupy" else None
    medium.synchronize()
    if timings:
        timings[0].record()
    start = perf_counter()
    result = operation()
    if timings:
        timings[1].record()
    medium.synchronize()
    seconds = perf_counter()-start
    event_ms = xp.cuda.get_elapsed_time(*timings) if timings else None
    if seconds <= 0:
        raise ArithmeticError("missing wall timing")
    return result, seconds, event_ms


def measure(args, label, left, right, names, describe, medium, *, preparation=None):
    if args.memory_case:
        if label != args.memory_case:
            return None
        arm = args.memory_arm
        location = args.output/f"{args.screen}-{label}-{arm}-cold"
        with DeviceTrace(args.trace_library,location) as trace:
            trace.mark("baseline")
            result = (left if arm == "A" else right)()
            if result[1] != names[arm == "B"]:
                raise ValueError("requested route did not execute")
            medium.synchronize()
            trace.mark("completed")
        result = json.loads((location/"peaks.json").read_bytes())
        final = device_memory(args.uuid)
        occupancy = compute_residency(args.uuid)
        if len(occupancy.keys()-args.initial_processes.keys()) != 1 or any(
                occupancy.get(pid) != value for pid,value in args.initial_processes.items()):
            raise ValueError("other CUDA device residents changed during the cold trial")
        charge = trace_charge(result,args.initial_memory,final)
        (location/"resource.json").write_text(json.dumps(dict(device_total=charge["cuda_total"],
            pool_live=result["cupy_live_peak_bytes"],pool_reserved=result["pool_reserved_driver_peak_bytes"],
            trace=str(location/"peaks.json"),accounting=charge,host_peak_rss_bytes=host_peak_rss(),
            process_residency=[args.initial_processes,occupancy]),indent=2,allow_nan=False)+"\n")
        raise SystemExit(0)
    order = ["AB"]*3+["BA"]*3
    random.Random(756903).shuffle(order)
    raw, error = [], []
    outputs = {}
    for index, direction in enumerate(["AB","BA",*order], -2):
        row = {}
        for arm in direction:
            operation = left if arm == "A" else right
            result, wall, event = timed(operation, medium)
            measured, executed, details = result
            requested = names[arm == "B"]
            if executed != requested:
                raise ValueError(f"requested {requested} but executed {executed}")
            row[arm] = dict(wall_s=wall, device_ms=event, requested=requested, executed=executed,
                            host_peak_rss_bytes=host_peak_rss())
            measurements = details.get("stage_dispatch_seconds")
            if measurements is not None:
                row[arm]["dispatch_stage_seconds"] = measurements
            outputs[arm] = (measured, details)
        a,b = [outputs[key][0] for key in ("A","B")]
        signed = np.where(np.isfinite(a), a-b, 0.)
        if not np.array_equal(np.isfinite(a),np.isfinite(b)):
            raise ArithmeticError("support changed between development arms")
        l2 = np.linalg.norm(signed.ravel())/max(1e-300,np.linalg.norm(np.nan_to_num(a).ravel()))
        amplitude = None
        if "J_sp_mean" in outputs["A"][1]:
            ja,jb = (outputs[key][1]["J_sp_mean"] for key in ("A","B"))
            amplitude = float(abs(ja-jb).max()/max(1e-300,abs(ja).max()))
        error.append(dict(relative_l2=float(l2), max_absolute_e2=float(abs(signed).max()),
                          complex_scaled=amplitude))
        if index >= 0:
            raw.append(dict(index=index,order=direction,control=row["A"],trial=row["B"]))
    peak = None
    if medium.name == "cupy":
        # Release the warmed device allocation pool before a separate
        # process starts its cold lifetime trace on the same physical GPU.
        medium.synchronize()
        medium.xp.get_default_memory_pool().free_all_blocks()
        peak = {}
        for arm in "AB":
            location = args.output/f"{args.screen}-{label}-{arm}-cold"
            receipt = location/"resource.json"
            if not receipt.exists():
                command = [sys.executable,"-B",str(Path(__file__).resolve()),*sys.argv[1:],
                           "--memory-case",label,"--memory-arm",arm]
                completed = subprocess.run(command,capture_output=True,text=True)
                location.mkdir(parents=True,exist_ok=True)
                (location/"invocation.json").write_text(json.dumps(dict(argv=command,exit=completed.returncode,
                    stdout=completed.stdout,stderr=completed.stderr),indent=2)+"\n")
            peak[arm] = (json.loads(receipt.read_bytes()) if receipt.exists() else
                         dict(device_total=None,trace=str(location/"invocation.json")))
    stats = dict(median_ratio=float(np.median([r["control"]["wall_s"]/r["trial"]["wall_s"] for r in raw])),
                 reference_shape=list(a.shape), reference_sha256=array_identity(a), trial_sha256=array_identity(b))
    acceptable = all(row["relative_l2"] <= 1e-9 and
                     (row["complex_scaled"] is None or row["complex_scaled"] <= 1e-10) for row in error)
    print(args.screen,label,stats["median_ratio"],max(r["relative_l2"] for r in error),flush=True)
    dimensions = {f"output_axis_{i}":length for i,length in enumerate(a.shape)}
    dimensions.update({key:length for key,length in describe.items() if type(length) is int and length > 0})
    maxima = {key:max(row[key] for row in error if row[key] is not None)
              for key in error[0] if any(row[key] is not None for row in error)}
    peaks = {key:max(row[key]["host_peak_rss_bytes"] for row in raw) for key in ("control","trial")}
    return dict(case=label, dimensions=dimensions, physical_settings=describe, control=names[0], trial=names[1],
                methods=list(names), pairs_s=[[r[key]["wall_s"] for key in ("control","trial")] for r in raw],
                order=[r["order"] for r in raw], errors=maxima, host_peak_bytes=list(peaks.values()),
                device_peak_bytes=None if peak is None else [peak[arm]["device_total"] for arm in "AB"],
                outcome=("development parity" if acceptable else "development numerical gate missed"),
                error=error, pairs=raw,
                warmups_each=2, cuda_peaks=peak, statistics=stats, preparation=preparation,
                science_passed=acceptable, status="development")


def window(args, medium):
    work = comparisons(args.screen, args.backend, args.data, args.packet, development=True)
    count = 1 if args.short else 3
    for label, case in list(work.items())[:count]:
        if args.memory_case and args.memory_case != label:
            continue
        prep = None
        if case.prepare and not args.memory_case:
            prepared = case.prepare()
            prep = dict(wall_seconds=prepared.preparation_seconds, bytes=prepared.resident_bytes)
        yield measure(args,label,*(lambda name=name: case.run(name) for name in case.names),
                      case.names,case.context["role_descriptor"],medium,preparation=prep)


def angular(args, medium):
    family = "SPARSE" if args.screen == "SPARSE" else "JOINT" if args.screen == "PACK" else "ANGLE"
    definition = json.loads((args.packet/"plans/window_workloads.json").read_bytes())
    pairs = {
        "ANGLE": [("dense_reference","pose_reuse")],
        "DEPTH": [("dense_reference","joint_strip"),("pose_reuse","joint_strip")],
        "SPARSE": [("dense_reference","sparse_harmonics")],
        "PACK": [("dense_reference","joint_strip"),("dense_reference","pose_reuse"),
                 ("dense_reference","sparse_harmonics"),("pose_reuse","joint_strip"),
                 ("sparse_harmonics","joint_strip")],
    }[args.screen]
    sizes = (8, 32) if args.short else (4, 8, 16, 32, 64, 128)
    for role in (0,) if args.short else (0,1,2):
        case = Workload(family,role,args.data,definition,development=True)
        for width in sizes:
            case.block = width
            for a,b in pairs:
                label = f"{LABELS[role]}-pole{width}-{a}-{b}"
                row = measure(args,label,lambda:case.run(args.backend,a),lambda:case.run(args.backend,b),
                              (a,b),case.coordinates | {"requested_pole_block":width},medium)
                if row is None:
                    continue
                if medium.name == "cupy" and row["cuda_peaks"]["B"]["device_total"] is None:
                    row["resource_observation"] = "trace did not certify a driver high water"
                yield row


def spectral(args, medium):
    cases = ((3,5,7,.172,.029),(4,7,13,.075,-.026)) if args.short else (
        (3,5,7,.172,.029),(4,7,13,.075,-.026),(4,37,65,.172,.031),(9,65,513,.075,.012),
        (17,129,65,.172,.024),(4,37,2049,.075,-.033))
    for index,(slots,poses,rays,pitch,shift) in enumerate(cases):
        plan = setup(args.data,pitch,rays,poses,slots,shaped_density=True,offset=shift)
        for width in (2,4) if args.short else (1,2,4,8,16):
            settings = dict(energy_block=width,pose_block=min(4,poses),ray_block=min(32,rays),
                            trial_workspace_bytes=64*2**20)
            def call(name):
                output = plan.run(backend=args.backend,recipe=name,**settings)
                provenance = json.loads(output.attrs["provenance_json"])
                actual, = provenance["executed_group_tiles"]
                return output.I_node_analyzed_integral.values,actual,provenance
            for baseline in ("compact","direct"):
                label = f"shape{index}-energy{width}-{baseline}"
                yield measure(args,label,lambda:call(baseline),lambda:call("spectral_batch"),
                              (baseline,"spectral_batch"),dict(slots=slots,poses=poses,rays=rays,pitch_mm=pitch,
                                shift_mm=shift,settings=settings),medium)


def preparation(args, medium):
    hardening = args.packet/"reference/ac/reference/previous"
    widths = (8,32) if args.short else (1,4,8,16,32,64,128,256)
    requests = {"O1": (None,), "O2": ((1,2),(4,2),(16,2),(64,2),(256,2)),
                "O3": ((1,8),(4,8),(16,8),(32,8),(128,8),(32,1),(32,2),(32,4),(32,32))}
    for family, shapes in requests.items():
        selected = widths if family == "O1" else widths[:2] if args.short else (8,32,128)
        for shape in shapes[:1] if args.short else shapes:
            for width in selected:
                case = make_comparison(family,args.backend,hardening,0,pole_widths=(width,width),
                                       development=True,development_shape=shape,spin_order=81)
                build = None
                if case.prepare is not None:
                    _, elapsed, device = timed(case.prepare, medium)
                    build = dict(seconds=elapsed, device_ms=device)
                label = family+f"-pole{width}"+("" if shape is None else f"-{shape[0]}x{shape[1]}")
                yield measure(args,label,*(lambda name=name:case.run(name) for name in case.names),
                              case.names,dict(family=family,pole_width=width,edit_shape=shape),
                              medium,preparation=build)


def pixels(args, medium):
    energy, distance, height = 2477.3, 147.2, 1.317
    beam = Beam.grazing(1.73, "s")
    node, weights = roots_legendre(151)
    for pitch in (.172,.075):
        panel = DetectorPanel((3,5), [distance,.351,height], [pitch,pitch],
                              u_hat=[0,1,0], v_hat=[0,0,1])
        points = panel.geometry(beam,[energy]).position_xyz_mm.values
        for beta in (0.,1.3e-9):
            n = distance/np.hypot(distance,height+.379*pitch)
            optical = OpticalConstants(None, 1-n+1j*beta, scope="bulk", quantity="index_decrement")
            stack = LayerStack(Layer("air"), [], Layer("back", optical))
            grain = ScatteringRegion("back", [[0.,0.,0.]], [1.])

            def transmission(s):
                return abs(2*s/(s+np.sqrt(s*s+(n+1j*beta)**2-1)))**2

            expected = np.zeros(panel.shape)
            for v,u in np.ndindex(panel.shape):
                _, y, z = points[v,u]
                y = y + .5*pitch*node[:,None]
                rho = np.hypot(distance, y)
                critical = np.clip(rho*np.sqrt(1-n*n)/n,z-.5*pitch,z+.5*pitch)
                t = (node+1)/2
                for edge in (z-.5*pitch, z+.5*pitch):
                    h = critical+(edge-critical)*t*t
                    radius = np.hypot(rho,h)
                    solid_angle = distance/radius**3*(2*t*abs(edge-critical))*(weights[:,None]*pitch/2)*(weights/2)
                    expected[v,u] += np.sum(transmission(h/radius)*(distance/rho)**2*solid_angle)
            expected *= transmission(-beam.k_in[2])

            def solve(name):
                result = layered_pixel_integral(stack,[energy],beam,panel,[grain],recipe=name,
                                               analyzer_weights=(1.,0.), backend=args.backend,
                                               rtol=1e-6,max_order=45)
                actual, = json.loads(result.attrs["provenance_json"])["executed_group_tiles"]
                assert result.pixel_resolved.values.all()
                return result.I_pixel_solid_angle.values.reshape(panel.shape),actual,{
                    "nodes":result.pixel_node_count.values.tolist()}
            label = f"pitch{pitch}-absorption{beta}"
            pair = measure(args,label,lambda:solve("compact"),lambda:solve("compact_batch"),
                           ("compact","compact_batch"),dict(pitch_mm=pitch,beta=beta,shape=panel.shape),medium)
            if pair is None:
                continue
            observed, _, detail = solve("compact_batch")
            error = observed-expected
            pair["independent_optical_reference"] = dict(powers=expected.tolist(),observed=observed.tolist(),
                signed_error=error.tolist(),max_relative=float(np.max(abs(error)/expected)), **detail)
            pair["science_passed"] &= bool(np.all(abs(error) <= 1e-14+1e-6*expected))
            yield pair

    for reflection in (0,1):
        for pitch in (.172,.075):
            model = experiment(args.data,pitch,reflection)
            panel, beam = model["panel"],model["beam"]
            records = []
            for aperture in model["aperture_definitions"]:
                before = perf_counter()
                cached = aperture.prepare(panel,beam,ENERGIES[0])
                cache_s = perf_counter()-before
                aperture.release()
                before = perf_counter()
                fresh = aperture.prepare(panel,beam,ENERGIES[0])
                fresh_s = perf_counter()-before
                np.testing.assert_array_equal(cached.accepted_solid_angle_sr,fresh.accepted_solid_angle_sr)
                center_area = model["geometry"].solid_angle_sr.values*fresh.center_selected
                signed = center_area-fresh.accepted_solid_angle_sr
                records.append(dict(fresh_seconds=fresh_s,cached_seconds=cache_s,
                    centers=int(fresh.center_selected.sum()),partial=int(np.count_nonzero(
                        (fresh.accepted_fraction > 0.) & (fresh.accepted_fraction < 1.-1e-12))),
                    exact_sum_sr=float(fresh.accepted_solid_angle_sr.sum()),
                    center_signed_sum_sr=float(signed.sum()),center_absolute_sum_sr=float(abs(signed).sum()),
                    fractional_map_sha256=array_identity(fresh.accepted_solid_angle_sr)))
            yield dict(case=f"aperture-{(100,20)[reflection]:03d}-{pitch}", shape=panel.shape,
                       energy_eV=ENERGIES[0],comparisons=records,science_passed=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--backend",required=True,choices=("numpy","cupy"))
    parser.add_argument("--screen",required=True,choices=(*ANGULAR,"ET","PREP","PIXEL",*WINDOWS))
    parser.add_argument("--trace-library",type=Path)
    parser.add_argument("--short",action="store_true")
    parser.add_argument("--memory-case",help=argparse.SUPPRESS)
    parser.add_argument("--memory-arm",choices=("A","B"),help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.backend=="cupy" and not args.trace_library:
        parser.error("pass the CUPTI allocation trace library")
    if len(os.sched_getaffinity(0)) != 1:
        parser.error("pin development measurements to one physical core")
    if args.memory_case:
        args.uuid = os.environ["CUDA_VISIBLE_DEVICES"]
        args.initial_memory = device_memory(args.uuid)
        args.initial_processes = compute_residency(args.uuid)
    medium=resolve_backend(args.backend)
    args.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    target=args.output/f"{args.screen}-{args.backend}.json"
    files={"id":args.screen,"backend":args.backend,"device":get_backend_info(args.backend),
           "worktree_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
           "python_implementation":package_code_digest(),"wheel_sha256":installed_wheel_digest(),
           "affinity":sorted(os.sched_getaffinity(0)), "rows":rows,"nominees":[]}
    runner=window if args.screen in WINDOWS else {"ET":spectral, "PREP":preparation, "PIXEL":pixels}.get(args.screen,angular)
    for row in runner(args,medium):
        if row is None:
            continue
        (rows if "pairs_s" in row else files.setdefault("geometry_maps", [])).append(row)
        partial=target.with_suffix(".tmp")
        partial.write_text(json.dumps(files,allow_nan=False,indent=2)+"\n")
        partial.replace(target)
    if args.memory_case:
        raise ValueError("cold trace case was absent from the selected screen")


if __name__ == "__main__":
    main()
