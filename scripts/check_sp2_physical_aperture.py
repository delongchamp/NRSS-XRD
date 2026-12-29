"""Independently integrate exact conic intervals with converged physical power."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import file_digest
import json
from multiprocessing import current_process
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.polynomial.legendre import leggauss

from check_ac_strips import depth_mixture, experiment, inputs
from check_sp2_angles import GRIDS
from NRSS_XRD import OOPConvergence
from NRSS_XRD.qualification import installed_wheel_digest
from qualify_cv import host_peak_rss


def solve(model, grids, backend, ray_block, rays):
    blocks = np.array_split(rays, max(1, (len(rays)+ray_block-1)//ray_block))
    return np.concatenate([
        sum(mass*depth_mixture(model, block, grids[mode], backend, mode, 0, method="joint_strip")[0]
            for mode, mass in enumerate((.6, .4))) for block in blocks
    ])


def pin(cores):
    index = current_process()._identity[-1]-1
    os.sched_setaffinity(0, {cores[index % len(cores)]})


def quadrature(point, axes, pitch, distance, crossing, order):
    """Use Gauss points in conic subintervals with linear local coordinates."""
    nodes, weights = leggauss(order)
    rays, masses = [], []
    hu, hv = pitch/2
    pieces = ((-hu, hu),) if crossing is None else crossing.parts
    for low, high in pieces:
        us = (low+high)/2+((high-low)/2)*nodes
        wa = ((high-low)/2)*weights
        for u, weight in zip(us, wa, strict=True):
            spans = ((point+u*axes[0], -hv, hv),) if crossing is None else crossing._intervals(u)
            for xyz, bottom, top in spans:
                vs = (top+bottom)/2+((top-bottom)/2)*nodes
                spots = xyz+vs[:,None]*axes[1]
                lengths = np.linalg.norm(spots,axis=-1)
                rays.append(spots/lengths[:,None])
                masses.append(weight*weights*((top-bottom)/2)*distance/lengths**3)
    return np.concatenate(rays), np.concatenate(masses)


def season(args):
    geometry = experiment(args.packet,args.pitch,int(args.hkl=="020"))
    model = inputs(geometry,64,args.workspace)
    grids = [OOPConvergence(48.,order,gamma_shift=.317,spin_shift=.173).rules()[0][1] for order in GRIDS[args.hkl]]
    panel, beam = geometry["panel"], geometry["beam"]
    positions = geometry["geometry"].position_xyz_mm.values
    axes = np.stack([panel.u_hat,panel.v_hat])
    distance = np.cross(*axes) @ panel.reference_xyz_mm
    energy = model["energies"][0]
    rows = []
    args.output.mkdir(exist_ok=True,parents=True)
    cores = args.cores or sorted(os.sched_getaffinity(0))
    original = partial(solve,model,grids,args.backend,args.ray_block)

    options={k:v if not isinstance(v,Path) else str(v) for k,v in vars(args).items()}
    with Path(__file__).open("rb") as stream:
        code=file_digest(stream,"sha256").hexdigest()
    points=dict(options=options,energy_eV=float(energy),wheel=installed_wheel_digest(),code_sha256=code)
    path=args.output/"recipe.json"
    payload=json.dumps(points,indent=2)+"\n"
    if path.exists() and path.read_text()!=payload:
        raise ValueError("the resolved aperture recipe changed")
    path.write_text(payload)

    def exact_power(rays):
        if pool is None:
            return original(rays)
        blocks = np.array_split(rays, min(len(cores),len(rays)))
        return np.concatenate(list(pool.map(original,blocks)))

    def run_parameters():
        for name,aperture in zip(("fixed","moving"),geometry["aperture_definitions"],strict=True):
            start=perf_counter()
            aperture.release()
            exact=aperture.prepare(panel,beam,energy)
            fresh=perf_counter()-start
            start=perf_counter()
            cached=aperture.prepare(panel,beam,energy)
            reused=perf_counter()-start
            np.testing.assert_array_equal(cached.accepted_solid_angle_sr,exact.accepted_solid_angle_sr)
            points=np.argwhere((exact.accepted_fraction>0.) & (exact.accepted_fraction<.95))
            center=np.array(panel.shape)//2
            pixels=[tuple(points[np.argmin(points[:,0])]),tuple(points[np.argmax(points[:,0])]),
                    tuple(center),tuple(center+[2,0])]
            center_values=exact_power(np.array([geometry["rays"][np.ravel_multi_index(x,panel.shape)] for x in pixels]))
            prior=[]
            for order in (3,4,5,7,9,17,25):
                samples=[quadrature(positions[pixel],axes,panel.pitch_mm,distance,exact._boundary.get(pixel),order)
                         for pixel in pixels]
                angular=np.array([mass.sum()-exact.accepted_solid_angle_sr[pixel]
                                  for pixel,(_,mass) in zip(pixels,samples,strict=True)])
                area=np.array([exact.accepted_solid_angle_sr[pixel] for pixel in pixels])
                if args.geometry_only:
                    print(args.hkl,args.pitch,name,order,float(np.max(abs(angular)/area)),flush=True)
                    continue
                batches=[None,None]
                times=[0.,0.]
                for arm in ((0,1) if len(prior)%2==0 else (1,0)):
                    start=perf_counter()
                    if arm==0:
                        batches[0]=[exact_power(rays) for rays,_ in samples]
                    else:
                        value=exact_power(np.concatenate([rays for rays,_ in samples]))
                        cuts=np.cumsum([len(mass) for _,mass in samples])[:-1]
                        batches[1]=np.split(value,cuts)
                    times[arm]=perf_counter()-start
                integrals,errors=[],[]
                for (_,mass),old,new in zip(samples,*batches,strict=True):
                    np.testing.assert_allclose(new,old,atol=1e-13,rtol=1e-10)
                    project=lambda value: np.einsum("r,rai->ai",mass,value)
                    integrals.append(project(new))
                    errors.append(project(new)-project(old))
                result=np.asarray(integrals)
                prior.append(result)
                rows.append(dict(aperture=name,pixel_order=order,energy_eV=float(energy),
                                 pixels=[list(map(int,pixel)) for pixel in pixels],
                                 physical_centers_mm=[positions[pixel].tolist() for pixel in pixels],
                                 center_selected=[bool(exact.center_selected[pixel]) for pixel in pixels],
                                 accepted_solid_angle_sr=area.tolist(),geometry_residual_sr=angular.tolist(),
                                 accepted_samples=[len(mass) for _,mass in samples],integrals=result.tolist(),
                                 unbatched_seconds=times[0],batched_seconds=times[1],
                                 center_power_e2=center_values.tolist(),
                                 center_weighted_e2_sr=(center_values*area[:,None,None]).tolist(),
                                 signed_center_minus_integral_e2_sr=(center_values*area[:,None,None]-result).tolist(),
                                 signed_batch_error=np.asarray(errors).tolist(),fresh_seconds=fresh,cached_seconds=reused,
                                 host_peak_rss_bytes=host_peak_rss(),worker_count=1 if pool is None else len(cores)))
                completed=args.output/"aperture.json"
                tmp=completed.with_suffix(".new")
                tmp.write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
                tmp.replace(completed)
                scale=np.maximum(abs(result),1e-24)
                discrepancy=float("inf")
                if len(prior)>=3:
                    a,b,c=prior[-3:]
                    discrepancy=float(max(np.max(abs(c-b)/scale),np.max(abs(b-a)/scale)))
                geometry_error=float(np.max(abs(angular)/area))
                print(args.pitch,name,order,times,geometry_error,discrepancy,flush=True)
                if discrepancy<=1e-8 and geometry_error<=1e-8:
                    break
            else:
                if not args.geometry_only:
                    raise ArithmeticError(f"{name} aperture integral exhausted the stratified pixel budget")

    if args.cores is not None:
        with ProcessPoolExecutor(len(cores),initializer=pin,initargs=(cores,)) as pool:
            run_parameters()
    else:
        pool=None
        run_parameters()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--backend",choices=("numpy","cupy"),required=True)
    p.add_argument("--hkl",required=True,choices=("100","020"))
    p.add_argument("--pitch",type=float,choices=(.172,.075),required=True)
    p.add_argument("--cores",type=int,nargs="+")
    p.add_argument("--ray-block",type=int,default=96)
    p.add_argument("--workspace",type=int,default=4*2**30)
    p.add_argument("--geometry-only",action="store_true")
    season(p.parse_args())
