"""Independently integrate phase intervals and smooth correlations on installed backends."""
import argparse
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
from NRSS_XRD import (Beam, CoherenceConvergenceError, CoherenceDomain, Crystal, Layer, LayerStack,
                      LayeredScattering, ScatteringRegion, UnsupportedCoherenceModelError)
from NRSS_XRD.backends import resolve_backend
from NRSS_XRD.qualification import installed_wheel_digest
from NRSS_XRD.sp2_dispatch import array_identity


def sampling(fractional,widths,phase,order):
    nodes,weights=np.polynomial.legendre.leggauss(order)
    samples=[]
    for u,w,t in zip(fractional.T,widths,phase,strict=True):
        if t is None:
            breakpoints=np.unique(np.r_[0.,1.,(-u)%1,(w-u)%1])
            lo,hi=breakpoints[:-1],breakpoints[1:]
            offsets=((hi+lo)[:,None]+(hi-lo)[:,None]*nodes)/2
            scale=(hi-lo)[:,None]*weights/2
            samples.append(list(zip(offsets.ravel(),scale.ravel(),strict=True)))
        else:
            samples.append([(t,1.)])
    return [(np.array([p for p,_ in coordinates]), np.prod([w for _,w in coordinates]))
            for coordinates in product(*samples)]


def explicit(cell, fractional, widths, q, factors, phases, rotation, center, order, background=None,
             wrong_uniform_intervals=False):
    direct=rotation@cell
    origin=center-direct@widths/2
    increments=np.array(list(product(*(np.arange(-1,int(np.ceil(d))+1) for d in widths))))
    coords=(fractional[:,None,:]+increments[None,:,:]).reshape(-1,3)
    labels=np.repeat(np.arange(len(fractional)),len(increments))
    trials=sampling(fractional,widths,phases,order)
    raw,mean=0.,0.
    empty=0.
    for phase,mass in trials:
        weight=1/len(trials) if wrong_uniform_intervals else mass
        full=coords+phase
        kept=np.all((full>=0)&(full<widths),axis=1)
        state=np.exp(-1j*q@(full[kept]@direct.T+origin).T) @ factors[labels[kept]]
        if background is not None:
            state+=background
        if not kept.any():
            empty+=weight
        mean+=weight*state
        raw+=weight*abs(state)**2
    return np.asarray(mean),np.asarray(raw),float(empty)


def arrays(value):
    return np.stack([value.real,value.imag],axis=-1).tolist() if np.iscomplexobj(value) else value.tolist()


def gate(rows,key,lhs,rhs,negative,**detail):
    np.testing.assert_allclose(lhs,rhs,rtol=1e-9,atol=1e-11)
    absolute=float(np.max(abs(lhs-rhs)))
    relative=float(np.linalg.norm(lhs-rhs)/max(np.linalg.norm(rhs),1e-300))
    wrong=float(np.max(abs(negative-rhs)))
    assert wrong > max(1e-8,100*absolute), (key,wrong,absolute)
    rows[key]=dict(production=arrays(lhs),reference=arrays(rhs),signed_error=arrays(lhs-rhs),
                  negative=arrays(negative),max_error=absolute,relative_error=relative,
                  negative_max_error=wrong,passed=True,**detail)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path)
    ap.add_argument("--backend",required=True,choices=("numpy","cupy"))
    ap.add_argument("--commit",required=True)
    args=ap.parse_args()
    begin=perf_counter()
    medium=resolve_backend(args.backend)
    rows={}
    cell=np.array([[3.44,.49,.3],[0.,2.92,.42],[0.,0.,2.76]])
    factors=np.array([1.25+.37j,-.63-1.1j])
    fractional=np.array([[.15,.29,.11],[.732,.481,.831]])
    rotation=Rotation.from_euler("zyx",[31.,21.,-13.],degrees=True).as_matrix()
    center=np.array([1.1,-.7,.56])
    q=np.array([[.026,.1,.01],[.85,-.65,.32],[-.85,.65,-.32],[1.32,.45,.033]])
    widths=np.array([1.36,.74,.85])
    widths_nm=np.array(widths)/10/np.linalg.norm(np.linalg.inv(cell),axis=1)
    phase=(None,None,.13)
    current=CoherenceDomain(widths_nm,phase=phase)
    resolved=current.resolve(cell,center_A=center,rotation=rotation)
    original=current.born(cell,fractional,q,factors,rotation=rotation,center_A=center,backend=args.backend)
    def read(result):
        return medium.to_host(result.per_window)[:,0,0].real
    ref=dict(center=center.tolist(),cell=cell.tolist(),fractional=fractional.tolist(),factors=arrays(factors),
             q=q.tolist(),widths_nm=widths_nm.tolist(),widths_in_cells=widths.tolist(),phase=phase,
             rotation=rotation.tolist(),explicit_order=7)
    m,p,empty=explicit(cell,fractional,widths,q,factors,phase,rotation,center,7)
    m_up,p_up,_=explicit(cell,fractional,widths,q,factors,phase,rotation,center,11)
    np.testing.assert_allclose(p,p_up,rtol=1e-13,atol=1e-13)
    np.testing.assert_allclose(m,m_up,rtol=1e-13,atol=1e-13)
    _,weighted_wrong,_=explicit(cell,fractional,widths,q,factors,phase,rotation,center,7,
                                wrong_uniform_intervals=True)
    gate(rows,"statistical_weights",read(original),p,weighted_wrong,empty_probability=empty,**ref)
    full=CoherenceDomain(widths_nm)
    full_result=full.born(cell,fractional,q,factors,rotation=rotation,center_A=center,backend=args.backend)
    _,full_expected,_=explicit(cell,fractional,widths,q,factors,(None,None,None),rotation,center,7)
    gate(rows,"overlap_reference",read(full_result),full_expected,read(original),method=full_result.diagnostics["executed"])
    translated=current.born(cell,(fractional+[[2,-1,1],[-1,2,1]])[::-1],q,factors[::-1],
                            rotation=rotation,center_A=center,backend=args.backend)
    moved=fractional.copy()
    moved[1]+=[.135,-.074,-.24]
    physical=current.born(cell,moved,q,factors,rotation=rotation,center_A=center,backend=args.backend)
    gate(rows,"box_reindex",read(translated),p,read(physical),same_shape_moved=moved.tolist())
    compensated=current.born(cell,fractional,q,factors,rotation=rotation,center_A=center,
                             reference="uniform",backend=args.backend)
    direct=rotation@cell
    background=-factors.sum()*np.prod(widths)*np.exp(-1j*q@center)*np.prod(np.sinc(q@direct*widths/(2*np.pi)),axis=1)
    target_mean,target_power,_=explicit(cell,fractional,widths,q,factors,phase,rotation,center,7,background)
    wrong_power=p-abs(background)**2
    gate(rows,"background",read(compensated),target_power,wrong_power,background_e=arrays(background))
    np.testing.assert_allclose(medium.to_host(compensated.mean_amplitude)[:,0],target_mean,atol=1e-12,rtol=1e-11)
    gate(rows,"normalization",medium.to_host(compensated.per_cell)[:,0,0].real,
         target_power/np.prod(widths),target_power,expected_cells=resolved.expected_cells,
         expected_volume_A3=resolved.expected_volume_A3)
    normal=resolved.widths
    incorrect=CoherenceDomain(widths_nm,width_basis="direct",phase=phase).resolve(cell).widths
    gate(rows,"api_units",normal,widths,incorrect,roundtrip=current.provenance())

    smooth_positions=np.array(list(product(range(-48,49),repeat=3))) @ cell.T
    lengths=np.array([.27,.38,.25])
    smooth_frame=Rotation.from_euler("zyx",[1.,12.,-24.],degrees=True).as_matrix()
    inside = np.max(np.abs(smooth_positions @ np.linalg.inv(cell).T), axis=1) < 39.5
    distance=(smooth_positions@smooth_frame)/(10*lengths)
    rotational_phase=np.exp(-1j*q@rotation@smooth_positions.T)
    exact={}
    for name,falloff in [("gaussian",np.exp(-.5*(distance**2).sum(axis=1))),
                         ("exponential",np.exp(-abs(distance).sum(axis=1)))]:
        model=CoherenceDomain(lengths,envelope=name,axes=smooth_frame)
        result=model.born(cell,[[0.,0.,0.]],q,[1.],rotation=rotation,backend=args.backend)
        measured=medium.to_host(result.per_cell)[:,0,0].real
        predicted=(rotational_phase @ falloff).real
        smaller=(rotational_phase[:,inside] @ falloff[inside]).real
        np.testing.assert_allclose(predicted,smaller,rtol=1e-12,atol=1e-13)
        wrong_distance=smooth_positions/(10*lengths)
        wrong=np.exp(-.5*(wrong_distance**2).sum(axis=1)) if name=="gaussian" else np.exp(-abs(wrong_distance).sum(axis=1))
        gate(rows,name,measured,predicted,(rotational_phase@wrong).real,diagnostics=result.diagnostics)
        try:
            model.resolve(cell)
        except UnsupportedCoherenceModelError as exc:
            rows[name]["unsupported_finite"]=str(exc)
        else:
            raise AssertionError("A smooth correlation was accepted as a finite box")
        exact[name]=predicted
    assert max(abs(exact["gaussian"]-exact["exponential"]))>.01
    try:
        CoherenceDomain(lengths,axes=smooth_frame,envelope="exponential").born(
            cell,[[0.,0.,0.]],q,[1.],rotation=rotation,backend=args.backend,max_lags=5)
    except CoherenceConvergenceError as exc:
        rows["explicit_tail_rejection"]=dict(diagnostic=str(exc),budget=5,passed=True)
    else:
        raise AssertionError("Insufficient tail budget expected to raise")

    beam=Beam.grazing(1.6,"s")
    layer=LayerStack(Layer("air"),[Layer("film",thickness_nm=100.)],Layer("back"))
    plan=LayeredScattering(layer,2477.6,beam.k_in,[beam.k_in*[1.,1.,-1.]],backend=args.backend)
    motif=Crystal(fractional,site_ids=["C1","C2"],cell=cell,fractional=True)
    diameter=(np.abs((rotation@cell)[2])*widths).sum()
    depth=diameter/2
    def segment(d):
        return ScatteringRegion.from_crystal("film",motif,factors,domain=current,rotation=rotation,
                                              origin_A=(0.,0.,-d))
    layer_raw=[]
    for along in (50.,depth):
        requested=segment(along)
        reference=plan.window_statistics(requested,method="path_overlap")
        alternative=plan.window_statistics(requested,method="path_fast")
        left,right=medium.to_host(alternative.per_window),medium.to_host(reference.per_window)
        np.testing.assert_allclose(left,right,rtol=1e-9,atol=1e-11)
        layer_raw.append(dict(depth_A=along,max_signed_e2=float(abs(left-right).max()),powers_e2=arrays(left)))
    try:
        plan.window_statistics(segment(depth-1e-6))
    except UnsupportedCoherenceModelError as exc:
        rows["cross_layer"]=dict(positives=layer_raw,expected_rejection=str(exc),maximum_overlap_A=1e-6,passed=True)
    else:
        raise AssertionError("Cross-interface vertex was accepted")
    with args.output.open("x") as f:
        json.dump(dict(backend=args.backend,device=str(medium.device),wheel_sha256=installed_wheel_digest(),
                       input_identity=array_identity(fractional),commit=args.commit,duration_s=perf_counter()-begin,
                       rows=rows),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
