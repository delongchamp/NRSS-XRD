"""Run independent 3-D signed tensor and explicit molecular graph controls."""
import argparse
from itertools import product
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from NRSS_XRD import CoherenceDomain, Crystal, FiniteDomain, LayeredScattering, ScatteringRegion
from NRSS_XRD.backends import resolve_backend
from NRSS_XRD.qualification import installed_wheel_digest
from check_sp2_window_physics import arrays, gate, sampling


def oracle(cell, sites, q, tensors, center, frame, phase, widths, order):
    start = center - frame@cell@widths/2
    repeats = np.array(list(product(*(range(-1,int(np.ceil(w))+1) for w in widths))))
    coords = (sites[:,None]+repeats).reshape(-1,3)
    ids = np.repeat(np.arange(len(sites)),len(repeats))
    local = (frame @ tensors @ frame.T).reshape(len(sites),9)
    qf = q@frame@cell
    mean = np.prod(widths)*np.exp(-1j*q@center)*np.prod(np.sinc(qf*widths/(2*np.pi)),axis=1)
    background = mean[:,None]*local.sum(axis=0)
    gram = np.zeros((len(q),9,9),complex)
    reference = np.zeros((len(q),9),complex)
    for shift,weight in sampling(sites,widths,phase,order):
        pair = coords+shift
        keep = np.all((pair>=0.)&(pair<widths),axis=1)
        phase_at = np.exp(-1j*q@(pair[keep]@cell.T@frame.T+start).T)
        vector = phase_at@local[ids[keep]]-background
        reference += weight*vector
        gram += weight*vector[:,:,None]*vector[:,None,:].conj()
    return reference,gram


def tensor(args, backend):
    from NRSS_XRD.conventions import wavelength_A
    from NRSS_XRD import Beam

    cell=np.array([[3.44,.49,.3],[0.,2.92,.42],[0.,0.,2.76]])
    frame=Rotation.from_euler("zyx",[31,21,-13],degrees=True).as_matrix()
    sites=np.array([[.15,.29,.11],[.732,.481,.831]])
    factors=np.array([[[1.2+.3j,.27,.31j],[.27,.8+.4j,.1],[.31j,.1,-.9]],
                      [[-1.5+.13j,-.1,.2],[-.1,1.1+.15j,.07],[.2,.07,.83-.63j]]])
    lengths=np.array([.312,.222,.241])
    center=np.array([1.1,-.7,.56])
    beam=Beam.grazing(1.6,"s")
    in_s=beam.polarization
    in_p=np.cross(beam.k_in,in_s)
    fields=np.array([in_s,in_p,.6*in_s+.8j*in_p])
    rays=np.array([[.7,.15,.69],[.61,-.13,.855],[.82,.24,.52]])
    rays/=np.linalg.norm(rays,axis=1,keepdims=True)
    q=(rays-beam.k_in)*2*np.pi/wavelength_A(2477.6)
    out_s=np.cross([0.,0.,1.],rays)
    out_s/=np.linalg.norm(out_s,axis=1,keepdims=True)
    out_p=np.cross(rays,out_s)
    law=np.einsum("rai,sj->rasij",np.stack([out_s,out_p],axis=1),fields).reshape(len(q),2,3,9)
    measure=lambda x: np.einsum("rasu,ruv,rasv->ras",law,x,law.conj()).real
    powers=[]
    for label, held in (("partial",(None,.38,None)),("full",(None,None,None))):
        domain=CoherenceDomain(lengths,phase=held)
        widths=10*lengths*np.linalg.norm(np.linalg.inv(cell),axis=1)
        args_at=(cell,sites,q,factors,center,frame,held,widths)
        prior=oracle(*args_at,7)
        fine=oracle(*args_at,10)
        np.testing.assert_allclose(prior[1],fine[1],atol=1e-12,rtol=1e-11)
        production=domain.born(cell,sites,q,factors,center_A=center,rotation=frame,
                                reference="uniform",backend=args.backend)
        weights=backend.to_host(production.per_window).reshape(fine[1].shape)
        mean=backend.to_host(production.mean_amplitude).reshape(fine[0].shape)
        np.testing.assert_allclose(mean,fine[0],atol=1e-11,rtol=1e-9)
        wrong_args=(cell,sites,q,factors.conj(),center,frame,held,widths)
        wrong=oracle(*wrong_args,7)[1]
        checks={}
        gate(checks,label,weights,fine[1],wrong,mean_e=arrays(mean),signed_mean_e=arrays(mean-fine[0]),
             independent_refinement_max_e2=float(abs(prior[1]-fine[1]).max()),method=production.diagnostics["executed"],
             analyzed_e2=measure(weights).tolist(),signed_analyzed_e2=(measure(weights)-measure(fine[1])).tolist(),
             anomalous_sign_perturbation_e2=(measure(wrong)-measure(fine[1])).tolist())
        powers.append(checks[label])
    return dict(passed=True, energy_eV=2477.6, k_in=beam.k_in.tolist(), k_out=rays.tolist(),
                fields=arrays(fields), analyzers=np.stack([out_s,out_p],axis=1).tolist(),
                q=q.tolist(), cell=cell.tolist(), center=center.tolist(), crystal_to_lab=frame.tolist(),
                factors=arrays(factors), fractional=sites.tolist(), face_widths_nm=lengths.tolist(), cases=powers)


def graph(args, backend):
    from check_ac_strips import experiment
    from check_p3ht_textured import motif_cell, tensor_setup
    from qualification_sp2_cases import _connected
    from connectivity import audit, fixture

    model=experiment(args.data,.172,1)
    c,groups,shift_a,shift_b=fixture(args.data)
    np.testing.assert_allclose(c.fractional,model["crystal"].fractional,rtol=0.,atol=1e-13)
    variant=tuple(_connected(c))
    reverse=np.arange(len(c.fractional))[::-1]
    seam=c.fractional%1
    wrapped=Crystal(seam,site_ids=c.site_ids,elements=c.elements,occupancy=c.occupancy,
                    displacement_A2=c.displacement_A2,cell=c.cell_A,fractional=True)

    def reorder(v):
        return Crystal(v.fractional[reverse],site_ids=np.asarray(v.site_ids)[reverse].tolist(),
                       elements=np.asarray(v.elements)[reverse].tolist(),occupancy=v.occupancy[reverse],
                       displacement_A2=v.displacement_A2[reverse],cell=v.cell_A,fractional=True)

    rays=model["rays"][[len(model["rays"])//2]]
    plan=LayeredScattering(model["stack"],2477.6,model["beam"].k_in,rays,backend=args.backend,recipe="direct")
    fields=model["beam"].fields([0.])
    rows=[]
    for repeats in (1,4):
        ints=np.array([4,1,repeats])
        domain=FiniteDomain(ints,c.cell_A,origin_A=-c.cell_A@(ints-1)/2)
        graphs={}
        for name,cut,shift in zip(("A","B"),variant,(shift_a,shift_b),strict=True):
            np.testing.assert_allclose(cut.fractional,c.fractional+shift[groups],rtol=0.,atol=1e-13)
            graphs[name]=audit(c,groups,cut.fractional,repeats)
            assert graphs[name]["fragment_counts_by_atom_count"]=={50*repeats:8}
        graphs["atom-wise wrapping"]=audit(c,groups,seam,repeats)
        assert graphs["atom-wise wrapping"]["whole_rings"]<graphs["A"]["whole_rings"]

        def capture(crystal, pose):
            grain,contrast,q0,elastic=tensor_setup(args.data,crystal,2477.6)
            region=ScatteringRegion.from_crystal("P3HT",grain,contrast,domain=domain,origin_A=(0.,0.,-500.),
                uniform_cell=motif_cell(grain),rotation=pose,elastic_terms=elastic,elastic_reference_Ainv=q0)
            result=plan.jones(region,return_paths=True)
            return backend.to_host(result),backend.to_host(plan.intensity(result.sum(axis=(-1,-2)),fields=fields))

        for chart,rotation in enumerate(model["charts"]):
            pose=Rotation.from_euler("zyx",[29.,13.,-7.],degrees=True).as_matrix()@rotation
            for name,cut in zip(("A","B"),variant,strict=True):
                a,power=capture(cut,pose)
                b,test=capture(reorder(cut),pose)
                w,wrong=capture(wrapped,pose)
                np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-10)
                np.testing.assert_allclose(power,test,rtol=1e-9,atol=1e-10)
                error=np.linalg.norm(w-a)/np.linalg.norm(a)
                assert error>1e-4
                rows.append(dict(counts=ints.tolist(),chart=chart,pose=pose.tolist(),cut=name,geometry=graphs,
                    signed_path_error_e=arrays(b-a),path_reference_e=arrays(a),power_e2=power.tolist(),
                    signed_power_error_e2=(test-power).tolist(),wrong_power_e2=wrong.tolist(),
                    wrong_path_relative_l2=float(error),realized_route=plan.last_recipe))
    return dict(passed=True, sites=list(c.site_ids), repeats=rows)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scripts",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("connected",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--backend",required=True,choices=("numpy","cupy"))
    parser.add_argument("--commit",required=True)
    parser.add_argument("--check",required=True,choices=("tensor","graph"))
    args=parser.parse_args()
    sys.path[:0]=list(map(str,(args.scripts,args.connected)))
    medium=resolve_backend(args.backend)
    started=perf_counter()
    selected={"tensor":("tensor_3d",tensor),"graph":("connected_graph",graph)}[args.check]
    name,call=selected
    detail=call(args,medium)
    with args.output.open("x") as stream:
        json.dump(dict(commit=args.commit,wheel_sha256=installed_wheel_digest(),backend=args.backend,
                       wall_s=perf_counter()-started,rows={name:detail}),stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__=="__main__":
    main()
