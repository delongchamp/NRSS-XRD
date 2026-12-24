"""Prepared motifs keep path, domain and fixed lab polarization phases."""

import numpy as np
import pytest

from NRSS_XRD import Beam, Crystal, FiniteDomain, Layer, LayerStack, LayeredScattering, ScatteringRegion, atomic_f0
from NRSS_XRD.azimuth import _rotations
from test_layers import index_layer


def check_azimuth(backend):
    film = index_layer("film", np.diag([4e-5+1e-6j,4e-5+1e-6j,7e-5+2e-6j]), thickness_nm=100)
    stack = LayerStack(Layer("air"), [film], index_layer("back",9e-5+4e-6j))
    beam = Beam.grazing(1.6, "p")
    pos = np.array([[.32,1.71,-.31],[1.7,4.3,2.3],[3.,-6.,1.4]])
    f = np.array([np.eye(3)*(1.3-.2j),np.diag([.2,1.3j,1.1]),[[.5,0,0],[0,.01,.34j],[0,.34j,.93]]])
    crystal = Crystal(pos, occupancy=[1,.61,.8])
    domain = FiniteDomain((3,2,2),[[10,2,.5],[0,12,1],[1,2,8]],origin_A=[-2.,3.,4.])
    origin = [3.,-6.,-410.]
    region = ScatteringRegion.from_crystal("film",crystal,f,origin_A=origin,domain=domain)
    u = np.array([-.025,-.01,.035])
    v = np.array([.006,.010,.014])
    rays = np.column_stack([np.sqrt(1-u*u-v*v),u,v])
    p = LayeredScattering(stack,2492.2,beam.k_in,rays,backend=backend)
    oracle = LayeredScattering(stack,2492.2,beam.k_in,rays)
    polar = np.array([p.incoming_basis[0],(.4j*p.incoming_basis[0]+p.incoming_basis[1])/np.sqrt(1.16)])
    rho = .71*np.outer(polar[0],polar[0].conj())+.29*np.outer(polar[1],polar[1].conj())
    angles = 2*np.pi*(np.arange(61)+.72)/61
    weights = np.vstack([np.exp(np.cos(angles-x)*2) for x in [0,.3,.92]])
    sites = np.array([1.,-.5,.3])
    atlas = p.prepare_azimuth(region,optical_u=np.linspace(-.04,.04,9),
                              optical_v=np.linspace(.004,.018,10),optical_spins=21,
                              coordinates="normal",elastic_terms={"S":sites},elastic_reference_Ainv=.12)
    analyzer = [0.,1.,.3]
    arguments = dict(weights=weights,coherency=rho,analyzer_basis=analyzer)
    out = atlas.run(angles,return_paths=True,**arguments)
    expected = []
    ref_f0 = atomic_f0("S", .12)
    for rayid,q in enumerate(p.q_lab_Ainv):
        pp = LayeredScattering(stack,2492.2,beam.k_in,rays[rayid])
        actual = f + (atomic_f0("S",np.linalg.norm(q))-ref_f0)*sites[:,None,None]*np.eye(3)
        choices = []
        for pose in _rotations(angles):
            g = ScatteringRegion.from_crystal("film",crystal,actual,origin_A=origin,domain=domain,rotation=pose)
            choices.append(pp.jones(g,return_paths=True)[0])
        expected.append(choices)
    np.testing.assert_allclose(p.backend.to_host(out.paths),expected,atol=5e-12,rtol=1e-12)
    projected = [oracle.intensity(j,coherency=rho,analyzer_basis=analyzer)
                 for j in np.asarray(expected).sum(axis=(-2,-1)).transpose(1,0,2,3)]
    projected = np.einsum("mrce,rm->rce",projected,weights/weights.sum(axis=1,keepdims=True))
    np.testing.assert_allclose(p.backend.to_host(out.power),projected,atol=5e-10,rtol=5e-12)
    sparse = atlas.run(angles,recipe="sparse",tolerance=1e-8,**arguments)
    harmonic = atlas.run(angles,recipe="harmonic",tolerance=1e-8,**arguments)
    assert sparse.diagnostics["executed_rays"] == {"sparse":3}
    assert harmonic.diagnostics["executed_rays"] == {"harmonic":3}
    assert sparse.diagnostics["table_builds"] == harmonic.diagnostics["table_builds"] == 1
    np.testing.assert_allclose(p.backend.to_host(harmonic.power),p.backend.to_host(sparse.power),atol=1e-9,rtol=1e-11)
    bad = atlas.run(angles,recipe="sparse",tolerance=0.,**arguments)
    assert bad.diagnostics["executed_rays"] == {"direct":3}
    assert bad.diagnostics["fallbacks"] == {"independent ray check exceeded tolerance":3}
    changed = atlas.run(angles,domain=FiniteDomain((1,1,1),np.eye(3)),recipe="sparse",
                        tolerance=1e-8,**arguments)
    assert changed.diagnostics["table_builds"] == 1
    assert not np.allclose(p.backend.to_host(changed.power),projected)
    atlas.release()
    assert atlas.run(angles,**arguments).diagnostics["table_bytes"] == 0


def test_prepared_azimuth():
    check_azimuth("numpy")


@pytest.mark.gpu
def test_prepared_azimuth_cuda():
    check_azimuth("cupy")
