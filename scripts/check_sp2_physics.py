"""Run the packet's independent physical targets and retain signed route outputs."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from NRSS_XRD.backends import get_backend_info
from NRSS_XRD.qualification import installed_wheel_digest


def fixture(folder, name):
    path = folder/(name+'.py')
    loader = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    return module


def document(case, actual, reference, rtol, atol, **info):
    observed = np.asarray(actual)
    expected = np.asarray(reference)
    np.testing.assert_allclose(observed,expected,rtol=rtol,atol=atol)
    error = observed-expected
    return dict(case=case,status='resolved',observed=observed.tolist(),reference=expected.tolist(),
                signed_residual=error.tolist(),rtol=rtol,atol=atol,passed=True,**info)


def spin(root):
    m = fixture(root,'test_spin_alias')
    rows = []
    for name,angle,spacing in (('backscatter',None,115.48420836321856),('forward',80.90090098499618,139.612769046334)):
        beam = m.Beam.grazing(1.6,'s')
        if angle is None:
            ray = -beam.k_in
        else:
            a = np.deg2rad(angle)
            ray = np.array([np.cos(a),0.,np.sin(a)])
        q = 2*np.pi/m.wavelength_A(m.ENERGY_EV)*(ray-beam.k_in)
        expected = [m.spin_reference(q,spacing),0.]
        stack = m.LayerStack(m.Layer('air'),[m.Layer('film',thickness_nm=100.)],m.Layer('back'))
        sites = m.ScatteringRegion('film',[[-spacing/2,0.,0.],[spacing/2,0.,0.]],[1.,1.],origin_A=(0.,0.,-500.))
        sample = m.LayeredPowder(stack,[m.ENERGY_EV],beam,[ray],sites,
                                 backend=os.environ['NRSS_REVIEW_BACKEND'],pole_block=8)
        for order in (65,385):
            config = m.OOPConvergence(48.,orders=(16,32,order))
            for route in ('oop_blocked','oop_fixed_retained','oop_gram'):
                physical = dict(q_Ainv=q.tolist(),k_out=ray.tolist(),spacing_A=spacing,eV=m.ENERGY_EV,
                                incidence_deg=1.6,tilt_sigma_deg=m.SIGMA_DEG,cap_deg=48.)
                common = dict(requested=route,orders=config.orders,physical=physical,units='e²',
                              oracle='Bessel J0 with SciPy adaptive quadrature in azimuth and Gaussian tilt')
                prepared = None
                try:
                    if route == 'oop_blocked':
                        answer = sample.run_continuous(config,[[m.SIGMA_DEG,0.,0.]],fields=beam.polarization,recipe=route)
                    else:
                        fixed = route == 'oop_fixed_retained'
                        prepared = sample.prepare_continuous(config,**({'fields':beam.polarization} if fixed else {}))
                        options = {} if fixed else {'fields':beam.polarization}
                        answer = prepared.run([[m.SIGMA_DEG,0.,0.]],recipe=route,**options)
                except m.OOPConvergenceError as error:
                    if order == 385:
                        raise
                    rows.append(dict(case=name,observed=None,reference=expected,status='exhausted',passed=True,
                                     valid=[False,False],diagnostic=str(error),rtol=1e-9,atol=1e-24,**common))
                else:
                    assert answer.diagnostics['executed'] == route
                    rows.append(document(name,answer.power.ravel(),expected,1e-9,1e-24,
                                         executed=answer.diagnostics['executed'],work=answer.diagnostics,**common))
                finally:
                    if prepared is not None:
                        prepared.release()
    return rows


def pixel(root):
    m = fixture(root,'test_yoneda_pixel')
    rows = []
    for pitch in (.172,.075):
        for absorption in (0.,1e-10):
            stack,panel,regions,index = m.fixture(pitch,absorption)
            target = m.fresnel(pitch,index,absorption,256)
            refined = m.fresnel(pitch,index,absorption,128)
            np.testing.assert_allclose(target,refined,rtol=1e-11,atol=1e-19)
            options = dict(rtol=m.RTOL,max_order=33,backend=m.BACKEND)
            light = m.IlluminationSchedule(m.BEAM,m.EnergySchedule([m.ENERGY]))
            for mode,route in (('standalone','direct'),('standalone','compact'),('standalone','compact_batch'),
                               ('standalone','auto'),('prepared','direct'),('prepared','compact'),
                               ('prepared','compact_batch'),('prepared','spectral_batch')):
                if mode == 'prepared':
                    scan = m.prepare_layered_scan(stack,light,panel,regions,pixel_integral=True,
                                                  analyzer_transmission=(1.,0.))
                    result = scan.run(recipe=route,**options)
                    actual = result.I_integral.item()
                else:
                    result = m.layered_pixel_integral(stack,[m.ENERGY],m.BEAM,panel,regions,recipe=route,
                        analyzer_weights=(1.,0.),atol_electron2_sr=m.ATOL,**options)
                    assert result.pixel_resolved.item() and result.valid.item()
                    actual = result.I_pixel_solid_angle.item()
                names = [key for key in result.data_vars if any(kw in key for kw in ('order','resolved','comput','integral'))]
                telemetry = {key:np.where(np.isfinite(result[key]),result[key],None).tolist() for key in names
                             if result[key].size < 128 and result[key].dtype.kind in 'fib'}
                executed = {key:value for key,value in result.attrs.items() if 'recipe' in key or 'backend' in key}
                rows.append(document(f'{mode}/{route}/{pitch}/{absorption}',actual,target,m.RTOL,m.ATOL,
                    requested=route,executed=executed,work=telemetry,independent_refinement_e2_sr=refined,
                    physical=dict(energy_eV=m.ENERGY,pitch_mm=pitch,absorption=absorption,substrate_n=index,
                                  pixel_center_mm=[m.X,0.,m.Z]),max_order=33,units='e² sr'))
    return rows


def extinction(root):
    m = fixture(root,'test_rotated_extinction')
    rows = []
    params = [[16.,0.,0.]]
    for input_angle in (0.,45.):
        field = m.field.__wrapped__(SimpleNamespace(param=input_angle))
        for eta in (0.,1e-5,1e-3):
            data = m.case.__wrapped__(field,SimpleNamespace(param=eta))
            sample,config,e,fixed,variable,expected = next(data)
            try:
                for route in ('oop_nested','oop_blocked','oop_fixed_retained','oop_power','oop_multi_retained','oop_gram'):
                    if route in ('oop_nested','oop_blocked'):
                        answer = sample.run_continuous(config,params,fields=e,recipe=route)
                    elif route in ('oop_fixed_retained','oop_power'):
                        answer = fixed.run(params,recipe=route)
                    else:
                        answer = variable.run(params,fields=e,recipe=route)
                    assert answer.power.shape == (1,1,1,2,1) and answer.diagnostics['executed'] == route
                    rows.append(document(f'{input_angle}/{eta}/{route}',answer.power.ravel(),expected,1e-7,1e-24,
                        requested=route,executed=answer.diagnostics['executed'],order=config.orders,
                        physical=dict(input_lab=e.tolist(),rotation_deg=input_angle,eta_rad=eta,rays=sample.rays.tolist(),
                                      lab_analyzer=sample.analyzer.tolist()),units='e²',work=answer.diagnostics))
            finally:
                next(data,None)
    return rows


def write(path, value):
    def scalar(obj):
        if isinstance(obj,np.generic):
            return obj.item()
        if isinstance(obj,np.ndarray):
            return obj.tolist()
        raise TypeError(str(type(obj)))

    with path.open('x') as stream:
        json.dump(value,stream,indent=2,allow_nan=False,default=scalar)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('review',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--backend',required=True,choices=('numpy','cupy'))
    parser.add_argument('--commit',required=True)
    parser.add_argument('--checks',nargs='+',default=('SP02','SP03','SP04'),choices=('SP02','SP03','SP04'))
    args = parser.parse_args()
    os.environ['NRSS_REVIEW_BACKEND'] = args.backend
    meta = dict(backend=args.backend,commit=args.commit,wheel_sha256=installed_wheel_digest(),
                precision='complex128',device=get_backend_info(args.backend))
    assert meta['wheel_sha256']
    for key, execute in (('SP02',spin),('SP03',pixel),('SP04',extinction)):
        if key in args.checks:
            rows = execute(args.review)
            write(args.output/f'{key}-{args.backend}.json',meta | {'rows':rows})
            print(key,args.backend,len(rows),flush=True)


if __name__ == '__main__':
    main()
