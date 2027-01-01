"""Check physical and equivalent Dudenko cuts on the archived (020) ray."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from NRSS_XRD import Crystal, FiniteDomain, LayeredScattering, OOPRule, layered_depth_powder
from NRSS_XRD.qualification import installed_wheel_digest
from check_ac_strips import DEPTHS, DEPTH_WEIGHTS, experiment, inputs
from check_sp2_angles import GRIDS
from qualification_sp2_cases import _connected


def relative(actual, expected):
    return float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("review", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", required=True, choices=("numpy","cupy"))
    parser.add_argument("--commit", required=True)
    parser.add_argument("--pole-block", type=int, default=128)
    parser.add_argument("--workspace", type=int, default=512*2**20)
    args = parser.parse_args()
    model = experiment(args.data,.172,1)
    crystal = model["crystal"]
    cut, _ = _connected(crystal)
    displacement = np.rint(cut.fractional-crystal.fractional).astype(int)
    relabeled = Crystal(cut.fractional-displacement, site_ids=crystal.site_ids, elements=crystal.elements,
                        occupancy=crystal.occupancy, displacement_A2=crystal.displacement_A2,
                        cell=crystal.cell_A,fractional=True)
    index = np.asarray([[1,0,0],[-1,0,0],[0,2,0],[0,-2,0],[2,-3,1]])
    agreement = float(abs(np.exp(-2j*np.pi*cut.fractional @ index.T)-
                          np.exp(-2j*np.pi*crystal.fractional @ index.T)).max())
    if agreement > 1e-13:
        raise ValueError("integer labels changed reciprocal-lattice phases")
    six = FiniteDomain.from_lengths((100.,10.,None),crystal.cell_A,counts=(None,None,1),
        directions=((1,0,0),(0,2,0),"c"),origin_A=-2.5*crystal.cell_A[:,0])
    center = model["rays"][[len(model["rays"])//2]]
    beam,stack = model["beam"],model["stack"]
    energy = 2477.6
    archive = json.loads((args.review/"termination.json").read_bytes())
    controls = dict(original=np.asarray(archive["original"]), translated=np.asarray(archive["translated_groups"]))
    arms = {"original":(crystal,model["domain"]), "same_cut":(relabeled,model["domain"]),
            "translated":(cut,model["domain"]), "six_repeat":(crystal,six)}
    rows, measured = [], {}
    for name,(basis,domain) in arms.items():
        state = inputs(model | dict(crystal=basis,domain=domain),args.pole_block,args.workspace)
        values = []
        for mode in range(2):
            for label in ("original_order","independent"):
                orders = (60, 197, 241) if name == "six_repeat" and mode == 1 else GRIDS["020"][mode]
                phases = (.317,.173)
                if label == "independent":
                    orders = (orders[0]+8, orders[1]+22, 313) if name == "six_repeat" and mode == 1 else (orders[0]+4, orders[1]+5, 241)
                    phases = (.687,.783)
                rule = OOPRule.solid_angle(48.,*orders,gamma_shift=phases[0],spin_shift=phases[1])
                plan = LayeredScattering(stack,energy,beam.k_in,center,backend=args.backend,
                                         trial_workspace_bytes=args.workspace)
                begin = perf_counter()
                parts, mixture, work = layered_depth_powder(plan,state["regions"][mode,1,1],rule,DEPTHS,DEPTH_WEIGHTS,
                    fields=beam.fields([0.]),pole_block=args.pole_block,method="joint_strip")
                if label == "original_order":
                    coarse = mixture
                    values.append(coarse[0])
                error = relative(coarse,mixture)
                rows.append(dict(case=name,chart=mode,orders=orders,shifts=phases,eV=energy,
                    elapsed_s=perf_counter()-begin,refinement=label,per_depth_e2=parts.tolist(),
                    depth_mixture_e2=mixture.tolist(),relative_l2=error,work=work,
                    domain=domain.provenance(), passed=error<=1e-9))
                print(name,mode,label,error,flush=True)
        measured[name] = .6*values[0]+.4*values[1]
    for name, expected in controls.items():
        actual = measured[name]
        error = relative(actual,expected)
        rows.append(dict(case=name+"_archived", reference_e2=expected.tolist(),observed_e2=actual.tolist(),
                         signed_e2=(actual-expected).tolist(),relative_l2=error,passed=error<=1e-9))
    same = relative(measured["same_cut"],measured["original"])
    changed = relative(measured["translated"],measured["original"])
    rows.append(dict(case="registration", max_bragg_phase_error=agreement,
        relabeled_relative_l2=same, physically_changed_relative_l2=changed,
        reindex_name="same_cut", passed=same<=1e-9 and abs(changed-archive["relative_change_l2"])<=1e-9))
    with args.output.open("x") as file:
        json.dump(dict(backend=args.backend,commit=args.commit,wheel_sha256=installed_wheel_digest(),
                       ordered_site_ids=crystal.site_ids,image_displacements=displacement.tolist(),
                       center_ray=center.tolist(),rows=rows),file,indent=2,allow_nan=False)
        file.write("\n")
    if not all(row["passed"] for row in rows):
        raise SystemExit("termination acceptance failed")


if __name__ == "__main__":
    main()
