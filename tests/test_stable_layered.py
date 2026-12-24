"""Check weak structured phases independently of both package reductions."""

import numpy as np
import pytest

from NRSS_XRD import Beam, Crystal, FiniteDomain, Layer, LayerStack, LayeredScattering, ScatteringRegion
from test_layers import index_layer


def check(backend):
    film = index_layer("film", np.diag([4e-5+3e-6j,4e-5+3e-6j,7e-5+5e-6j]), thickness_nm=100)
    stack = LayerStack(Layer("air"),[film],index_layer("back",9e-5+4e-6j))
    wide = np.array([-.3,-.031,.023,.2])
    exit = np.array([.006,.008,.012,.179])
    rays = np.column_stack((np.sqrt(1-wide**2-exit**2),wide,exit))
    kin = Beam.grazing(1.6,"p").k_in
    xyz = [[0,0,0],[1e-4,.3e-4,.6e-4],[2.3e-4,.61e-4,2e-4]]
    crystal = Crystal(xyz)
    tensor = np.array([[1+.1j,.3-.5j,.14],[.3-.5j,-.8j,.4],[.14,.4,1.3-.2j]])
    f = np.array([1,-2,1])[:,None,None]*tensor
    vectors = [[18.3,1.2,2.],[-.25,7.5,-1.],[.38,.8,4.5]]
    domain = FiniteDomain((24,3,2),vectors,origin_A=[1.7,-.3,0.])
    orig = np.array([.06,-.12,-19.9])
    other = np.array([5.02,-1.2,-30.])

    def put(origin):
        return ScatteringRegion.from_crystal("film",crystal,f,domain=domain,origin_A=origin)

    public = LayeredScattering(stack,2477.6,kin,rays)
    inc, rev = public._fields("film",np.array([-orig[2]]),paths=True)
    coeff = np.einsum("rbuq,qp,avp->rbauv",rev[0],tensor,inc[0])
    signs = np.array([1.,-1.])
    hi = np.stack([m.depth_wave_number_Ainv[...,1] for m in public._modes_in]).astype(np.clongdouble)
    ho = np.stack([m.depth_wave_number_Ainv[:,1] for m in public._modes_rev],axis=1).astype(np.clongdouble)
    slope = (hi[None,None,:,None,None]*signs[None,None,None,None,:]
             + ho[:,:,None,None,None]*signs[None,None,None,:,None])
    copies = np.indices((24,3,2)).reshape(3,-1).T
    shifts = copies @ np.array(vectors,dtype=np.longdouble).T + domain.origin_A.astype(np.longdouble)
    q = public.q_lab_Ainv[:,:2].astype(np.longdouble)

    def independent(origin):
        coords = (origin.astype(np.longdouble) + shifts[:,None,:] + np.array(xyz,dtype=np.longdouble)).reshape(-1,3)
        planar = q @ coords[:,:2].T
        dy = -coords[:,2] + np.longdouble(orig[2])
        weights = np.tile([1,-2,1],len(shifts))
        phase = np.exp(1j*(slope[...,None]*dy-planar[:,None,None,None,None,:]))
        return coeff*(phase @ weights).astype(complex)

    want = independent(orig) + independent(other)
    for route in ("direct","incident_reuse","compact","translations"):
        p = LayeredScattering(stack,2477.6,kin,rays,backend=backend,recipe=route)
        got = p.backend.to_host(p.jones([put(orig),put(other)],return_paths=True))
        assert p.last_stable_regions == 2
        cap = abs(want).max(axis=0)
        error = abs(got-want)/np.where(cap>0,cap,1.)
        assert error.max() < 3e-10


@pytest.mark.skipif(np.finfo(np.longdouble).nmant <= 52, reason="extended precision unavailable")
def test_conditioned_absorbing_paths():
    check("numpy")


@pytest.mark.gpu
@pytest.mark.skipif(np.finfo(np.longdouble).nmant <= 52, reason="extended precision unavailable")
def test_conditioned_absorbing_paths_cuda():
    check("cupy")
