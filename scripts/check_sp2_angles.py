"""Compare corrected finite-strip angular grids with independent refinements."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from NRSS_XRD import FiniteDomain, LayeredPowder, OOPConvergence, OOPRule
from NRSS_XRD.qualification import installed_wheel_digest
from check_ac_strips import DEPTHS, DEPTH_WEIGHTS, depth_mixture, experiment, inputs


GRIDS = {"100": ((20,43,65),(20,43,65)), "020": ((44,65,129),(52,129,145))}
SHIFTS = (.317,.173)
REFINEMENTS = {
    "reference": (0,0,0,0.,0.),
    "tilt": (8,0,0,0.,0.),
    "azimuth": (0,16,0,.37,0.),
    "spin": (0,0,112,0.,.61),
    "joint": (8,16,112,.37,.61),
}


def apply_case(cfg, job):
    args, case = cfg, job
    reflection, pitch, chart, label = case
    if args.backend == "numpy" and args.cores:
        from multiprocessing import current_process

        worker = current_process()._identity[0] if current_process()._identity else 1
        os.sched_setaffinity(0, {args.cores[(worker-1)%len(args.cores)]})
    model = experiment(args.data,pitch,int(reflection=="020"))
    model["depth_weights"] = DEPTH_WEIGHTS
    if args.six_repeat:
        if reflection != "020":
            raise ValueError("six repeats use the (020) representative tile")
        cell = model["crystal"].cell_A
        domain = FiniteDomain.from_lengths((100.,10.,None),cell,counts=(None,None,1),
                                            directions=((1,0,0),(0,2,0),"c"),origin_A=-2.5*cell[:,0])
        model["domain"] = domain
    base = GRIDS[reflection][chart]
    variant = REFINEMENTS[label]
    orders = [a+b for a,b in zip(base,variant[:3],strict=True)]
    shifts = [a+b for a,b in zip(SHIFTS,variant[3:],strict=True)]
    cov = OOPConvergence(48.,tuple(orders),gamma_shift=shifts[0],spin_shift=shifts[1])
    physical = inputs(model,args.pole_block,args.workspace_bytes)
    nv,nu = model["panel"].shape
    p = model["apertures"][1][1]
    partial = np.flatnonzero((p.accepted_fraction > 0.) & (p.accepted_fraction < 1.-1e-10))
    target = p.center_selected
    accepted = np.flatnonzero(target)
    center = nv//2*nu+nu//2
    probes = dict(center=center, fractional=int(partial[len(partial)//2]),
                  far_flank=int(accepted[-1]), low_exit=int(accepted[0]),
                  azimuth_tail=center+nu*3+nu//2)
    if args.center_only:
        probes = {"center":center}
    rays = model["rays"][list(probes.values())]
    energies = physical["energies"]
    begin = perf_counter()
    by_energy = []
    for slot in ([1] if args.center_only else (0,1,2)):
        region = physical["regions"][chart,1,slot]
        request = LayeredPowder(model["stack"],[energies[slot]],model["beam"],rays,region,
                                backend=args.backend,pole_block=args.pole_block,workspace_bytes=args.workspace_bytes)
        grid = OOPRule.solid_angle(48.,*orders,gamma_shift=shifts[0],spin_shift=shifts[1])
        bounds = request._spin_certificate((("fixed",grid),),cov)
        output, work = depth_mixture(physical,rays,grid,args.backend,chart,slot,method=args.method)
        print(reflection,pitch,chart,label,float(energies[slot]),"maximum e2",float(output.max()),flush=True)
        by_energy.append(dict(energy_eV=float(energies[slot]), power_e2=output.tolist(), work=work,
                              bandwidth=bounds[0].tolist(), residual_bound_e2=bounds[1].tolist()))
    return dict(reflection=reflection,pitch_mm=pitch,chart=chart,refinement=label,orders=orders,
                shifts=shifts,rays=rays.tolist(),pixels=probes,elapsed_s=perf_counter()-begin,powers=by_energy,
                domain=model["domain"].provenance())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--backend",choices=("numpy","cupy"),required=True)
    parser.add_argument("--commit")
    parser.add_argument("--reflection",choices=("100","020"),required=True)
    parser.add_argument("--pitch",type=float,choices=(.172,.075),required=True)
    parser.add_argument("--center-only",action="store_true")
    parser.add_argument("--six-repeat",action="store_true")
    parser.add_argument("--cores",type=int,nargs="+")
    parser.add_argument("--pole-block",type=int,default=64)
    parser.add_argument("--workspace-bytes",type=int,default=256*2**20)
    parser.add_argument("--method",choices=("dense_reference","joint_strip"),default="joint_strip")
    parser.add_argument("--refinements",nargs="+",choices=tuple(REFINEMENTS),default=list(REFINEMENTS))
    args=parser.parse_args()
    if "reference" not in args.refinements:
        parser.error("include the reference grid")
    jobs=[(args.reflection,args.pitch,chart,label) for chart in (0,1) for label in args.refinements]
    rows=[]
    origin = installed_wheel_digest()
    if args.cores and args.backend=="numpy" and len(args.cores)>1:
        with ProcessPoolExecutor(max_workers=len(args.cores)) as pool:
            rows=list(pool.map(apply_case,[args]*len(jobs),jobs))
    else:
        rows=[apply_case(args,job) for job in jobs]
    gates=[]
    for mode in (0,1):
        reference,=[row for row in rows if row["chart"]==mode and row["refinement"]=="reference"]
        for row in rows:
            if row["chart"]!=mode or row is reference:
                continue
            for standard,finer in zip(reference["powers"],row["powers"],strict=True):
                a,b=[np.asarray(item["power_e2"]) for item in (standard,finer)]
                delta=a-b
                scale=abs(b).max(axis=0)
                weak=abs(b)<=1e-7*scale
                ratio=np.divide(abs(delta),abs(b),where=~weak,out=np.zeros_like(a))
                relative=float(np.linalg.norm(delta)/max(1e-300,np.linalg.norm(b)))
                peak=float(abs(delta).max()/max(1e-300,abs(b).max()))
                weak_max=float(abs(delta[weak]).max(initial=0.))
                dims=np.unravel_index(abs(delta).argmax(),delta.shape)
                gates.append(dict(chart=mode,refinement=row["refinement"],energy_eV=standard["energy_eV"],
                                  max_channel_relative=float(ratio.max()),relative_l2=relative,peak_rel=peak,
                                  max_weak_e2=weak_max,signed_error_e2=float(delta[dims]),
                                  index=list(map(int,dims)),passed=bool(relative<=1e-9 and peak<=1e-9 and
                                    ratio.max()<=1e-7 and np.all(abs(delta[weak])<=np.minimum(1e-8,
                                      (np.broadcast_to(scale,b.shape)*1e-11)[weak])))))
    with args.output.open("x") as stream:
        json.dump(dict(backend=args.backend,commit=args.commit,wheel_sha256=origin,rows=rows,accuracy=gates),stream,
                  indent=2,allow_nan=False)
        stream.write("\n")
    if not all(gate["passed"] for gate in gates):
        raise SystemExit("one or more angular grids failed the independent refinements")


if __name__=="__main__":
    main()
