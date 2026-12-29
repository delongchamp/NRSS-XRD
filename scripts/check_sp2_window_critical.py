"""Integrate a statistical two-site film across a clipped critical-angle pixel."""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.special import roots_legendre

from NRSS_XRD import (Beam, CoherenceDomain, Crystal, DetectorPanel, Layer, LayeredScattering,
                      LayerStack, OpticalConstants, RadialAperture, ScatteringRegion)
from NRSS_XRD.qualification import installed_wheel_digest


def clipped_rule(pitch, x, z, critical_index, energy, beam, order, cut_height):
    t,w = roots_legendre(order)
    y = t*pitch/2
    rho = np.hypot(x,y)
    vertical = np.hypot(x,cut_height)
    target = (beam.k_in[0]*x+beam.k_in[2]*cut_height)/vertical
    k = 2*np.pi*energy/12398.419843320026
    max_q = k*np.sqrt(2*(1-target))
    a = beam.k_in[2]**2-target**2
    b = 2*beam.k_in[0]*x*beam.k_in[2]
    c = (beam.k_in[0]*x)**2-target**2*rho**2
    upper = np.minimum(z+pitch/2,(-b-np.sqrt(b*b-4*a*c))/(2*a))
    assert np.all((upper>z-pitch/2)&(upper<z+pitch/2))
    crossing = rho*np.sqrt((1-critical_index)*(1+critical_index))/critical_index
    assert np.all((crossing>z-pitch/2)&(crossing<upper))
    nodes = (1+t)/2
    groups=[]
    for edge in (z-pitch/2,upper):
        zz = crossing[:,None] + (edge-crossing)[:,None]*nodes**2
        rr = np.hypot(rho[:,None],zz)
        weights = w[:,None]*pitch/2*w[None,:]/2
        weights = weights*2*abs(edge-crossing)[:,None]*nodes*x/rr**3
        directions = np.stack((x/rr,np.broadcast_to(y[:,None],rr.shape)/rr,zz/rr),axis=-1)
        groups.append((directions.reshape(-1,3),weights.ravel()))
    return groups,max_q


def oracle(film, rays, phase_order):
    t,w = roots_legendre(phase_order)
    knots = np.unique(np.r_[0.,(-film.U)%1.,(film.WIDTH/film.PERIOD-film.U)%1.,1.])
    z = (film.U[:,None]+np.arange(-2,4)).ravel()
    factors = np.repeat(film.F,6)
    degrees = np.rad2deg(np.arcsin(rays[:,2]))
    output = np.zeros(len(rays))
    wrong = np.zeros(len(rays))
    for lo,hi in zip(knots[:-1],knots[1:],strict=True):
        for phase,mass in zip((hi+lo)/2+(hi-lo)/2*t,(hi-lo)/2*w,strict=True):
            use = (z+phase>=0)&(z+phase<film.WIDTH/film.PERIOD)
            depths = film.START+film.PERIOD*(z[use]+phase)
            paths = np.einsum('s,srp,sqi->rpi',factors[use],film.fields(degrees,depths),film.fields(film.IN,depths))
            output += mass*abs(paths.sum(axis=(1,2)))**2
            wrong += mass*(abs(paths)**2).sum(axis=(1,2))
    projection = rays[:,0]**2/(rays[:,0]**2+rays[:,1]**2)
    return output*projection,wrong*projection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('packet',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--backend',required=True,choices=('numpy','cupy'))
    parser.add_argument('--commit',required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('independent_film',args.packet/'tools/film_window.py')
    film = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(film)
    beam = Beam.grazing(film.IN,'s')
    x = 145.
    nc = 1.-film.STACK[1].real
    z = x*np.sqrt((1-nc)*(1+nc))/nc
    domain = CoherenceDomain((.1,.1,film.WIDTH/10),phase=(0.,0.,None))
    crystal = Crystal(np.column_stack((np.full(2,.5),np.full(2,.5),-film.U)),
                      site_ids=['C1','C2'],cell=np.diag([1.,1.,film.PERIOD]),fractional=True)
    region = ScatteringRegion.from_crystal('film',crystal,film.F,domain=domain,
                                           origin_A=(0.,0.,-film.START-film.WIDTH/2))
    rows=[]
    for pitch in (.172,.075):
        panel = DetectorPanel((1,1),(x,0.,z),(pitch,pitch),u_hat=(0.,1.,0.),v_hat=(0.,0.,1.))
        for absorp in (2e-7,1e-9):
            film.STACK[1] = 3.6e-5+1j*absorp
            coating,base = [OpticalConstants(None,index,scope='bulk',quantity='index_decrement')
                            for index in film.STACK[1:]]
            stack = LayerStack(Layer('air'),[Layer('film',coating,thickness_nm=100.)],Layer('sub',base))
            reference, wrong = [], []
            reference_orders = [96,160]
            for order in reference_orders:
                samples,max_q = clipped_rule(pitch,x,z,nc,film.ENERGY,beam,order,z+.37*pitch)
                evaluated = [oracle(film,rays,32) for rays,_ in samples]
                reference.append([float(weights @ v[0]) for v,(_,weights) in zip(evaluated,samples,strict=True)])
                wrong.append([float(weights @ v[1]) for v,(_,weights) in zip(evaluated,samples,strict=True)])
            np.testing.assert_allclose(reference[0],reference[1],rtol=1e-8,atol=1e-17)
            trials = []
            checked_orders = []
            same_node_residual = []
            for order in (16,32,48,64):
                samples,max_q = clipped_rule(pitch,x,z,nc,film.ENERGY,beam,order,z+.37*pitch)
                powers = []
                pair_errors = []
                for rays,weights in samples:
                    solver = LayeredScattering(stack,film.ENERGY,beam.k_in,rays,backend=args.backend)
                    _,raw,_,details = solver.window_power(region,fields=beam.polarization,analyzer_basis='surface',
                                                           method='path_fast')
                    assert details['executed']=='path_fast'
                    pointwise = solver.backend.to_host(raw)[:,0,0]
                    independent,_ = oracle(film,rays,32)
                    np.testing.assert_allclose(pointwise,independent,rtol=1e-8,atol=1e-12)
                    pair_errors.append(float(abs(pointwise-independent).max()))
                    powers.append(float(weights @ pointwise))
                trials.append(powers)
                same_node_residual.append(pair_errors)
                checked_orders.append(order)
                if np.allclose(trials[-1],reference[-1],rtol=1e-6,atol=1e-17):
                    break
            area = float(RadialAperture((.001,max_q)).prepare(panel,beam,film.ENERGY).accepted_solid_angle_sr.item())
            actual_area = sum(float(w.sum()) for _,w in samples)
            np.testing.assert_allclose(actual_area,area,rtol=2e-9,atol=1e-16)
            np.testing.assert_allclose(trials[-1],reference[-1],rtol=1e-6,atol=1e-17)
            separation = max(abs(np.asarray(wrong[-1])-reference[-1]))/max(reference[-1])
            assert separation>.01
            rows.append(dict(pitch_mm=pitch,film_absorption=absorp,clip_q_Ainv=max_q,
                exact_area_sr=area,split_area_sr=actual_area,reference_orders=reference_orders,installed_orders=checked_orders,
                reference_e2_sr=reference,observed_e2_sr=trials,wrong_incoherent_e2_sr=wrong,
                wrong_relative_peak=float(separation),max_pointwise_absolute_e2=same_node_residual,
                signed_e2_sr=(np.asarray(trials[-1])-reference[-1]).tolist(),passed=True))
            print(pitch,absorp,rows[-1]['signed_e2_sr'],flush=True)
    with args.output.open('x') as stream:
        json.dump(dict(backend=args.backend,commit=args.commit,wheel_sha256=installed_wheel_digest(),
                       pieces=['below critical line','above critical line'],rows=rows),stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__=='__main__':
    main()
