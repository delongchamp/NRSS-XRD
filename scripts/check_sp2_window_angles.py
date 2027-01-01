"""Compare continuous statistical texture against explicit phase quadrature."""

import argparse
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from NRSS_XRD import (CoherenceDomain, Crystal, LayeredPowder, LayerStack, Layer,
                      OOPConvergence, OOPConvergenceError, OOPRule, ScatteringRegion)
from NRSS_XRD.conventions import wavelength_A
from NRSS_XRD.qualification import installed_wheel_digest
from check_ac_strips import experiment
from qualify_cv import host_peak_rss


def rotations(cap, orders, shifts, chart):
    b, g, s = orders
    nodes, weights = np.polynomial.legendre.leggauss(b)
    span = 1-np.cos(np.deg2rad(cap))
    z = 1-span*(1+nodes)/2
    gamma = 2*np.pi*(np.arange(g)+shifts[0])/g
    theta = 2*np.pi*(np.arange(s)+shifts[1])/s
    n = np.stack((np.sqrt(1-z[:,None]**2)*np.cos(gamma),np.sqrt(1-z[:,None]**2)*np.sin(gamma),
                  np.broadcast_to(z[:,None],(b,g))),axis=-1).reshape(-1,3)
    x = np.array([1.,0.,0.])-n*n[:,[0]]
    x /= np.linalg.norm(x,axis=-1,keepdims=True)
    frame = np.stack((x,np.cross(n,x),n),axis=-2)
    c, k, zero, one = np.cos(theta),np.sin(theta),np.zeros(s),np.ones(s)
    spin = np.stack((c,-k,zero,k,c,zero,zero,zero,one),axis=-1).reshape(s,3,3)
    angular_mass = np.repeat(weights*span*np.pi/g, g)*np.exp(-.5*(np.degrees(np.arccos(n[:,2]))/16)**2)
    uniform = np.broadcast_to(angular_mass[:,None]/s,(len(n),s))
    modulated = uniform*(1+.22*np.cos(theta-.2))
    raw = np.stack((uniform.ravel(),modulated.ravel()))
    return (spin[None] @ frame[:,None] @ chart).reshape(-1,3,3),raw/raw.sum(axis=1,keepdims=True)


def phase_samples(site, widths, phase, order):
    r, w = np.polynomial.legendre.leggauss(order)
    cuts = np.unique(np.r_[0.,1.,(-site[:,0])%1,(widths[0]-site[:,0])%1])
    shifts = np.array(list(product(range(-2,4),repeat=3)))
    points = (site[:,None]+shifts).reshape(-1,3)
    labels = np.repeat(np.arange(len(site)),len(shifts))
    for a,b in zip(cuts[:-1],cuts[1:],strict=True):
        for t,mass in zip((a+b)/2+(b-a)/2*r,(b-a)/2*w,strict=True):
            phase_at = points+[t,*phase]
            valid = np.all((phase_at>=0)&(phase_at<widths),axis=-1)
            yield phase_at[valid]-widths/2,labels[valid],mass


def oracle(k_in, ray, fields, cell, widths, phase, fractional, factors, poses, masses, phase_order):
    q = 2*np.pi/wavelength_A(2477.6)*(ray-k_in)
    q_crystal = np.einsum('i,rij,jk->rk',q,poses,cell)
    direction = np.array([-ray[1],ray[0],0.])
    direction /= np.linalg.norm(direction)
    analyzer = np.stack((direction,np.cross(ray,direction)))
    lab = np.einsum('rij,sjk,rlk->rsil',poses,factors,poses)
    jones = np.einsum('ai,rkij,sj->rkas',analyzer,lab,fields)
    background = np.prod(widths)*np.prod(np.sinc(q_crystal*widths/(2*np.pi)),axis=-1)
    background = background[:,None,None]*jones.sum(axis=1)
    power = np.zeros(background.shape)
    for positions, ids, mass in phase_samples(fractional,widths,phase,phase_order):
        coherent = np.einsum('rk,rkas->ras',np.exp(-1j*q_crystal @ positions.T),jones[:,ids])-background
        power += mass*abs(coherent)**2
    return np.einsum('wq,qas->was',masses,power)/np.prod(widths)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--backend',required=True,choices=('numpy','cupy'))
    parser.add_argument('--commit',required=True)
    args=parser.parse_args()
    model=experiment(args.data,.172,1)
    beam = model['beam']
    fields = beam.fields([0.])
    ray = beam.k_in*[1.,1.,-1.]
    stack=LayerStack(Layer('air'),[Layer('film',thickness_nm=100.)],Layer('back'))
    cell=np.array([[3.6,.3,.5],[0.,2.8,.4],[0.,0.,3.2]])
    fractional=np.array([[.33,.26,.52],[.51,.35,.48]])
    factors=np.array([[[1.2+.3j,.27,0.],[.27,.8+.4j,.1],[0.,.1,-.9]],
                      [[-1.5+.13j,-.1,.2],[-.1,1.1+.15j,.07],[.2,.07,.83]]])
    lengths=(.46,.35,.33)
    widths=np.array(lengths)*10/np.linalg.norm(cell,axis=0)
    fixed_phase=(.27,.38)
    crystal=Crystal(fractional,cell=cell,fractional=True,site_ids=('C1','C2'))
    domain=CoherenceDomain(lengths,width_basis='direct',phase=(None,*fixed_phase))
    order=(10,16,17)
    shift=(.317,.173)
    detail=[]
    for index,chart in enumerate(model['charts']):
        region=ScatteringRegion.from_crystal('film',crystal,factors,domain=domain,rotation=chart,
                origin_A=(0.,0.,-500.),window_reference='uniform')
        sample=LayeredPowder(stack,[2477.6],beam,[ray],region,backend=args.backend,analyzer_basis='surface')
        begin=perf_counter()
        limited=OOPConvergence(48.,(2,3,3),gamma_shift=shift[0],spin_shift=shift[1])
        try:
            sample.run_continuous(limited,[[16.,0.,0.]],fields=fields,recipe='oop_blocked')
        except OOPConvergenceError as error:
            rejection=str(error)
        else:
            raise ValueError('the deliberately limited continuous request was not rejected')
        config=OOPConvergence(48.,order,gamma_shift=shift[0],spin_shift=shift[1])
        observed=sample.run_continuous(config,[[16.,0.,0.]],fields=fields,recipe='oop_blocked')
        actual=observed.power[0,0,0]
        controls={}
        for label,orders,offset in (
                ('base',order,shift),('tilt',(18,16,17),shift),('azimuth',(10,29,17),(shift[0]+.37,shift[1])),
                ('spin',(10,16,39),(shift[0],shift[1]+.61)),('joint',(18,29,39),(shift[0]+.37,shift[1]+.61))):
            pose,mass=rotations(48.,orders,offset,chart)
            target=oracle(beam.k_in,ray,fields,cell,widths,fixed_phase,fractional,factors,pose,mass,24)
            np.testing.assert_allclose(actual,target[0],rtol=1e-9,atol=1e-13)
            controls[label]=dict(orders=orders,shifts=offset,phase_order=24,pose_count=len(pose),
                refined=target[0].tolist(),nonuniform_spin=target[1].tolist(),signed_e2=(actual-target[0]).tolist())
        finite=OOPRule.solid_angle(48.,*order,gamma_shift=shift[0],spin_shift=shift[1])
        pose,_=rotations(48.,order,shift,chart)
        angle = -finite.spin_rad[0]
        c, s = np.cos(angle), np.sin(angle)
        reverse_spin=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
        np.testing.assert_allclose(finite.rotations @ chart,reverse_spin @ pose[::order[2]],rtol=0.,atol=2e-15)
        detail.append(dict(chart=index,orders=order,observed_e2=actual.tolist(),reference=controls,
                           deliberately_exhausted=rejection,work=observed.diagnostics,
                           seconds=perf_counter()-begin,host_peak_bytes=host_peak_rss(),passed=True))
        print(index,detail[-1]['seconds'],flush=True)
    with args.output.open('x') as file:
        json.dump(dict(commit=args.commit,wheel_sha256=installed_wheel_digest(),backend=args.backend,
                       fixture='skew tensor with fixed laboratory E',cell=cell.tolist(),window_nm=lengths,
                       positions=fractional.tolist(),phase=(None,*fixed_phase),rows=detail),file,indent=2,allow_nan=False)
        file.write('\n')


if __name__=='__main__':
    main()
