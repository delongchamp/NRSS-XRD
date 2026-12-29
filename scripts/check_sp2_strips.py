"""Independently compare complete fixed-resource SP2 strips and plot their native q maps."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from NRSS_XRD.qualification import stable_digest


BACKENDS = ("numpy","cupy")
PHYSICAL = ("pitch","reflection","orders","secondary_orders","physical_inputs","wheel_sha256")
ARRAYS = ("modal","power","center_weighted_integral","signal_only_counts","measured_counts",
          "signal_area_counts","measured_area_counts")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def compare(cpu,gpu,key):
    a, b = (obj[key] for obj in (cpu,gpu))
    np.testing.assert_array_equal(np.isfinite(a),np.isfinite(b))
    np.testing.assert_array_equal(a[1] if key != "modal" else a[:,1],a[3] if key != "modal" else a[:,3])
    np.testing.assert_array_equal(b[1] if key != "modal" else b[:,1],b[3] if key != "modal" else b[:,3])
    support = np.isfinite(a)
    a,b = (np.where(support,arm,0.) for arm in (a,b))
    error = b-a
    index = np.unravel_index(abs(error).argmax(),a.shape)
    rel_l2 = np.linalg.norm(error)/max(1e-300,np.linalg.norm(a))
    channel_axes = tuple(range(a.ndim-2))
    scale = abs(a).max(axis=channel_axes,keepdims=True)
    peak = np.max(abs(error)/np.where(scale==0.,1.,scale))
    weak = support & (abs(a) <= 1e-7*scale)
    weak_scaled = np.max(np.where(weak,abs(error)/np.where(scale==0.,1.,scale),0.))
    weak_absolute = abs(error[weak]).max(initial=0.)
    resolved = np.max(np.divide(abs(error),abs(a),out=np.zeros_like(a),where=support & ~weak))
    observed = dict(relative_l2=float(rel_l2), peak_relative=float(peak), weak_scaled=float(weak_scaled),
                    weak_absolute=float(weak_absolute), resolved_relative=float(resolved),
                    signed_max_error=float(error[index]),max_error_index=list(map(int,index)))
    if (rel_l2>1e-9 or peak>1e-9 or weak_scaled>1e-11 or weak_absolute>1e-8 or resolved>1e-7
            or np.any((scale==0.) & (error!=0.))):
        raise ValueError(f"independent {key} strip gate failed: {observed}")
    return observed


def plot(cpu,gpu,directory,label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    q = cpu["q_lab_Ainv"][1]
    u,v = q[...,1],np.hypot(q[...,0],q[...,2])
    a,b = [arm["power"][1,...,0,0] for arm in (cpu,gpu)]
    fig, axes = plt.subplots(1,3,figsize=(10.5,4.3),layout="constrained")
    for ax,image,name in zip(axes,[a,b,b-a],["NumPy power","CUDA power","Signed CUDA − NumPy"],strict=True):
        data = ax.pcolormesh(u,v,image,shading="nearest",cmap="coolwarm" if name.startswith("Signed") else "viridis")
        ax.set(title=name,xlabel=r"$q_y$ (Å$^{-1}$)",ylabel=r"$\sqrt{q_x^2+q_z^2}$ (Å$^{-1}$)",aspect="equal")
        fig.colorbar(data,ax=ax,label="Power (e²)")
    target = directory/(label+"-q.png")
    fig.savefig(target,dpi=190)
    plt.close(fig)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("strips",type=Path)
    parser.add_argument("angular",type=Path)
    parser.add_argument("scaling",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--commit",required=True)
    parser.add_argument("--wheel",required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    by_backend = {backend:[] for backend in BACKENDS}
    for hkl in ("100","020"):
        for pitch in (172,75):
            label = f"{hkl}-{pitch}"
            roots = [args.strips/backend/label for backend in BACKENDS]
            requests = [read(root/"request.json") for root in roots]
            physical = [{key:req[key] for key in PHYSICAL} for req in requests]
            if physical[0]!=physical[1] or physical[0]["wheel_sha256"]!=args.wheel:
                raise ValueError("the two strips require identical science inputs and installed wheels")
            reports = [read(root/"report.json") for root in roots]
            for r, workers in zip(reports,(24,1),strict=True):
                if r["workers"]!=workers or r["resumed_from_completed_tiles"] or len(r["individual_host_peaks_bytes"])!=workers:
                    raise ValueError("matched application timing requires one complete fixed-resource invocation")
            with (np.load(roots[0]/"strips.npz",allow_pickle=False) as cpu,
                  np.load(roots[1]/"strips.npz",allow_pickle=False) as gpu):
                for name in ("q_lab_Ainv","angular_fraction","readout_support"):
                    np.testing.assert_array_equal(cpu[name],gpu[name])
                checks = {key:compare(cpu,gpu,key) for key in ARRAYS}
                figure = plot(cpu,gpu,args.output,label)
                aperture = dict(summed_sr=cpu["angular_fraction"].sum(axis=(-2,-1)).tolist(),
                                counts_summed=cpu["signal_area_counts"].tolist())
            angular_file = args.angular/(label+".json")
            angular = read(angular_file)
            if angular["commit"] != args.commit or angular["wheel_sha256"] != args.wheel or not all(
                    row["passed"] for row in angular["accuracy"]):
                raise ValueError("missing installed independent angular gate")
            for backend,root,report in zip(BACKENDS,roots,reports,strict=True):
                scaling = read(args.scaling/f"WF-{backend}.json")
                if not scaling["rows"]:
                    raise ValueError("missing actual worker scaling")
                memory = dict(bounds=report["summed_peak_upper_bound_bytes"],workers=report["individual_host_peaks_bytes"])
                by_backend[backend].append(dict(hkl=hkl,pitch_um=pitch,shape=report["reference_shape"],
                    energy_eV=report["energy_eV"],wall_s=report["wall_seconds"],fixed_resources=True,
                    workers=report["workers"],physical_parity=True,input_sha256=stable_digest(physical[0]),
                    output_sha256=sha(root/"strips.npz"),cross_backend_rel_l2=max(
                        row["relative_l2"] for row in checks.values()),observables=checks, q_figure=figure.name,
                    angular={"path":str(angular_file),"sha256":sha(angular_file),"comparisons":len(angular["accuracy"])},
                    aperture=aperture,stages={"tiles":report["tiles"],"probe_peak_host":memory},
                    scaling={row["configuration"]:row["median_seconds"] for row in scaling["rows"]}))
    for backend,rows in by_backend.items():
        with (args.output/f"SP09-{backend}.json").open("x") as stream:
            json.dump(dict(commit=args.commit,wheel_sha256=args.wheel,backend=backend,rows=rows),stream,
                      indent=2,allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
