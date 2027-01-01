"""Evaluate the SP2 finite-pose window and termination models on detector tiles."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

from NRSS_XRD import CoherenceDomain, FiniteDomain, LayeredScattering, ScatteringRegion
from NRSS_XRD.backends import resolve_backend
from NRSS_XRD.qualification import installed_wheel_digest, stable_digest
from check_ac_strips import DEPTHS, DEPTH_WEIGHTS, ENERGIES, experiment, response_maps
from check_p3ht_dwba import motif_cell
from check_p3ht_textured import tensor_setup
from qualification_sp2_cases import _connected
from qualify_cv import host_peak_rss


def rotation(beta, gamma, spin):
    b, g, s = np.deg2rad([beta, gamma, spin])
    rz = lambda a: np.array([[np.cos(a), -np.sin(a), 0.], [np.sin(a), np.cos(a), 0.], [0., 0., 1.]])
    tilt = np.array([[np.cos(b), 0., np.sin(b)], [0., 1., 0.], [-np.sin(b), 0., np.cos(b)]])
    return rz(s) @ tilt @ rz(g)


def pixel_positions(model):
    nv, nu = model['panel'].shape
    middle = nu//2
    geometry = model['apertures'][1][1]
    support = geometry.center_selected.reshape(nv,nu)[:,middle]
    accepted = int(np.flatnonzero(support)[-1])
    fraction = geometry.accepted_fraction.reshape(nv,nu)[:,middle]
    clipped = next(row for row in range(accepted+1, min(nv,accepted+4)) if 0 < fraction[row] < 1) if (
        any(0 < fraction[row] < 1 for row in range(accepted+1,min(nv,accepted+4)))) else accepted
    if not 0 < fraction[clipped] < 1:
        clipped = int(np.flatnonzero((fraction > 0)&(fraction < 1))[-1])
    if accepted == clipped:
        accepted -= 1
    selected = {'center':(nv//2,middle),'accepted':(accepted,middle),'clipped':(clipped,middle),
                'weak':(max(1, int(np.flatnonzero(support)[0])+2),nu-2)}
    donors = sorted({(v+dv,u+du) for v,u in selected.values() for dv,du in ((0,0),(0,1),(0,-1),(1,0),(-1,0))
                     if 0 <= v+dv < nv and 0 <= u+du < nu})
    return selected, np.array(donors)


def store_json(path, contents):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(contents,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def sha(path):
    with path.open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()


def archive_energy(path, proof, arrays):
    with NamedTemporaryFile(dir=path.parent,prefix="energy-",suffix=".tmp",delete=False) as stream:
        pending = Path(stream.name)
        np.savez_compressed(stream,receipt=json.dumps(proof,allow_nan=False),**arrays)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def read_energy(path, proof, models, rays, poses):
    suffixes = ("_raw","_cell","_mean","_n")
    with np.load(path,allow_pickle=False) as source:
        expected = {model+suffix for model,_,_ in models for suffix in suffixes}
        if set(source.files) != expected | {"receipt"}:
            raise ValueError(f"changed energy checkpoint members at {path}")
        stored = json.loads(str(source["receipt"]))
        if any(stored[key] != value for key,value in proof.items()):
            raise ValueError(f"changed energy or physical request at {path}")
        readings = {model:tuple(source[model+suffix] for suffix in suffixes) for model,_,_ in models}
    common = (poses,len(DEPTHS),rays)
    for raw,cell,mean,count in readings.values():
        if (raw.shape!=(*common,2,3) or cell.shape!=raw.shape or mean.shape!=(*common,2,2)
                or count.shape!=() or count<=0 or not np.isfinite(count)
                or raw.dtype!=np.float64 or cell.dtype!=np.float64 or mean.dtype!=np.complex128
                or any(not np.isfinite(output).all() for output in (raw,cell,mean))):
            raise ValueError(f"incomplete energy checkpoint data at {path}")
        np.testing.assert_allclose(raw,cell*count,rtol=2e-15,atol=1e-20)
    sidecar = path.with_suffix(".json")
    receipt = stored | {"sha256":sha(path)}
    if sidecar.exists():
        if json.loads(sidecar.read_bytes())!=receipt:
            raise ValueError(f"changed energy checkpoint checksum at {path}")
    else:
        store_json(sidecar,receipt)
    return readings


def power_at_poses(plan, state, rotations, fields, medium, models, control_ray):
    grain, contrast, q0, elastic = state
    a,b = _connected(grain)
    finite = motif_cell(grain)
    options = dict(elastic_terms=elastic,elastic_reference_Ainv=q0)
    observed = {}
    for name,domain,component in models:
        started = perf_counter()
        powers, cells, signed = [], [], []
        statistical = isinstance(domain,CoherenceDomain)
        for pose_index, pose in enumerate(rotations):
            per_depth, normalized, means = [], [], []
            for depth_index, depth in enumerate(DEPTHS):
                region = ScatteringRegion.from_crystal('P3HT', {'A':a,'B':b}.get(component,grain), contrast,
                    origin_A=(0.,0.,-depth),rotation=pose,domain=domain,
                    uniform_cell=None if statistical else finite,window_reference='uniform' if statistical else None,
                    **options)
                if statistical:
                    cell, raw, mean, details = plan.window_power(region,fields=fields,method='path_fast')
                    if details["executed"] != "path_fast":
                        raise ValueError("the fixed window application did not execute its declared method")
                    number = details['expected_cells']
                    if pose_index == 0 and depth_index == 1:
                        probe = LayeredScattering(plan.stack,plan.energy_eV,plan.k_in,plan.k_out[[control_ray]],
                                                   backend=medium.name)
                        ref_cell,ref_raw,ref_mean,ref = probe.window_power(region,fields=fields,method='path_overlap')
                        for lhs,rhs in ((cell,ref_cell),(raw,ref_raw),(mean,ref_mean)):
                            np.testing.assert_allclose(medium.to_host(lhs)[[control_ray]],medium.to_host(rhs),
                                                       atol=1e-10,rtol=1e-9)
                else:
                    mean = plan.jones(region)
                    raw = plan.intensity(mean,fields=fields)
                    number = int(domain.copies)
                    cell = raw/number
                result = [medium.to_host(x) for x in (raw,cell,mean)]
                np.testing.assert_allclose(result[0],result[1]*number,rtol=2e-15,atol=1e-20)
                for store,value in zip((per_depth,normalized,means),result,strict=True):
                    store.append(value)
            powers.append(per_depth)
            cells.append(normalized)
            signed.append(means)
        observed[name] = (np.asarray(powers),np.asarray(cells),np.asarray(signed),number,
                          dict(seconds=perf_counter()-started,host_peak_bytes=host_peak_rss(),
                               requested='path_fast' if statistical else plan.last_recipe))
        print(name, int(plan.energy_eV), len(plan.k_out), round(observed[name][-1]['seconds'],3),flush=True)
    return observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('packet',type=Path)
    parser.add_argument('data',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--backend',required=True,choices=('numpy','cupy'))
    parser.add_argument('--hkl',required=True,choices=('100','020'))
    parser.add_argument('--pitch',required=True,type=float,choices=(.172,.075))
    parser.add_argument('--commit',required=True)
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--energy-index',type=int,choices=(0,1,2),help="checkpoint one distinct energy")
    args = parser.parse_args()
    if args.pilot and args.energy_index is not None:
        parser.error("the pilot already uses its own single energy")
    medium = resolve_backend(args.backend)
    model = experiment(args.data,args.pitch,int(args.hkl=='020'))
    selected,donors = pixel_positions(model)
    if args.pilot:
        donors = np.array([selected['center']])
        selected = {'center':selected['center']}
    v,u = donors.T
    nv,nu = model['panel'].shape
    flat = v*nu+u
    rays = model['rays'][flat]
    control_ray, = np.flatnonzero(np.all(donors==selected['center'],axis=-1))
    description = json.loads((args.packet/'plans/window_workloads.json').read_bytes())
    charts = np.array(description['chart_indices'])
    rotations = [rotation(*angles) @ model['charts'][chart] for angles,chart in zip(
        description['poses_beta_gamma_spin_deg'],charts,strict=True)]
    shape = (10.,1.,3.08)
    cell = model['crystal'].cell_A
    pitches = 1/np.linalg.norm(np.linalg.inv(cell),axis=1)
    integer = pitches*np.array([4,1,1])/10
    six = FiniteDomain.from_lengths((100.,10.,None),cell,counts=(None,None,1),
                                   directions=((1,0,0),(0,2,0),'c'),origin_A=-2.5*cell[:,0])
    connected4 = FiniteDomain((4,1,4),cell,origin_A=-cell @ np.array([1.5,0.,1.5]))
    models = [('statistical',CoherenceDomain(shape),None),('historical',model['domain'],None),('six',six,None),
              ('connected_a',model['domain'],'A'),('connected_b',model['domain'],'B'),
              ('connected_a4',connected4,'A'),('connected_b4',connected4,'B'),
              ('integer_box',CoherenceDomain(integer),None),
              ('shifted_integer_box',CoherenceDomain(integer,phase=(.13,.47,.71)),None)]
    if args.pilot:
        models = models[:1]
        rotations = rotations[:1]
    energies,inverse = np.unique(ENERGIES,return_inverse=True)
    if args.pilot:
        energies = np.array([2477.6])
        inverse = np.array([0])
    fields = model['beam'].fields([0.])
    args.output.mkdir(parents=True,exist_ok=True)
    identity = dict(commit=args.commit,wheel_sha256=installed_wheel_digest(),backend=args.backend,
                    reflection=args.hkl,pitch_mm=args.pitch,pilot=args.pilot,energy_eV=energies[inverse].tolist(),
                    depths_A=list(DEPTHS),depth_mass=list(DEPTH_WEIGHTS),window_width_nm=shape,
                    selected=selected,donor_pixels=donors.tolist(),poses=np.asarray(rotations).tolist(),
                    ray_directions=rays.tolist(),illustrative_c=True,
                    packet_source_sha256=sha(args.data/"SOURCE.sha256"),
                    poses_spec_sha256=sha(args.packet/"plans/window_workloads.json"),
                    fields=np.stack((fields.real,fields.imag),axis=-1).tolist())
    manifest = args.output/'inputs.json'
    request = stable_digest(identity)
    if manifest.exists() and stable_digest(json.loads(manifest.read_bytes()))!=request:
        raise ValueError("physical request differs from the existing application checkpoint")
    if not manifest.exists():
        store_json(manifest,identity)
    readings = {}
    indices = range(len(energies)) if args.energy_index is None else (args.energy_index,)
    for index in indices:
        energy = energies[index]
        proof = dict(request_sha256=request,energy_index=index,energy_eV=float(energy))
        path = args.output/f'energy-{index}.npz'
        if not path.exists():
            if path.with_suffix(".json").exists():
                raise ValueError(f"orphaned energy receipt at {path}")
            plan = LayeredScattering(model['stack'],energy,model['beam'].k_in,rays,backend=args.backend,
                                     trial_workspace_bytes=256*2**20)
            observed = power_at_poses(plan,tensor_setup(args.data,model['crystal'],energy),rotations,fields,
                                      medium,models,control_ray)
            arrays = {name+suffix:array for name,values in observed.items()
                      for suffix,array in zip(('_raw','_cell','_mean','_n'),values[:4],strict=True)}
            archive_energy(path,proof | {"models":{key:value[4] for key,value in observed.items()}},arrays)
        readings[index] = read_energy(path,proof,models,len(rays),len(rotations))
    if args.pilot or args.energy_index is not None:
        return
    chart_mass = np.array([.6,.4])
    pose_mass = chart_mass[charts]/np.bincount(charts)[charts]
    reduced = {}
    omega = np.array([[radius.accepted_solid_angle_sr for radius in pair] for pair in model['apertures']])
    for name,_,_ in models:
        raw, cell_power, mean, counts = (np.array([readings[i][name][j] for i in inverse]) for j in range(4))
        mixed = np.einsum('p,d,epdrav->erav',pose_mass,DEPTH_WEIGHTS,raw)
        explicit = sum(pose_mass[p]*DEPTH_WEIGHTS[d]*raw[:,p,d] for p in range(4) for d in range(3))
        np.testing.assert_allclose(mixed,explicit,rtol=2e-15,atol=1e-20)
        missing = np.ones((nv,nu),bool)
        missing[v,u] = False
        map_power = np.zeros((4,nv,nu,2,3))
        map_power[:,v,u] = mixed
        measured_support = (omega>0.) & ~missing
        signal,measured,valid = response_maps(omega[...,None,None]*map_power[:,None],measured_support)
        reduced.update({name+'_raw_e2':raw, name+'_cell_e2':cell_power, name+'_cells':counts,
                        name+'_mean_e':mean,name+'_mixed_raw_e2':mixed,name+'_signal_counts':signal[:,:,v,u],
                        name+'_measured_counts':measured[:,:,v,u],name+'_valid':valid[:,:,v,u]})
    reduced.update(pixels=donors,solid_angle_sr=omega[:,:,v,u],pose_masses=pose_mass,
                   depth_masses=DEPTH_WEIGHTS,energy_eV=np.asarray(ENERGIES))
    result = args.output/'application.npz'
    tmp = args.output/'application.tmp.npz'
    np.savez_compressed(tmp,**reduced)
    tmp.replace(result)
    records = []
    for location,point in selected.items():
        k, = np.flatnonzero(np.all(donors==point,axis=-1))
        for name,_,_ in models:
            power = reduced[name+'_mixed_raw_e2'][:,k]
            count = reduced[name+'_measured_counts'][:,:,k]
            records.append(dict(location=location,model=name,pixel=list(point),power_e2=power.tolist(),
                measured_counts=np.where(np.isfinite(count),count,None).tolist(),
                valid=reduced[name+'_valid'][:,:,k].tolist()))
    store_json(args.output/'application.json',identity | dict(records=records,raw_sha256=sha(result),pose_mass=pose_mass.tolist()))
    import matplotlib.pyplot as plt

    fig,ax = plt.subplots(figsize=(8,4),layout='constrained')
    for name,_,_ in models:
        values = [row['power_e2'][1][0][0] for row in records if row['model']==name]
        ax.plot(list(selected), values, marker='o', label=name.replace('_',' '))
    ax.set(ylabel='Analyzed power (e²)',title=f'P3HT ({args.hkl}), {args.pitch*1000:g} µm, 2477.6 eV')
    ax.legend(fontsize='small',ncols=2)
    fig.savefig(args.output/'window-models.png',dpi=180)


if __name__ == '__main__':
    main()
