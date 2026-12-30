"""Check finite sizing and common-phase coherence through public calls."""

import json

import numpy as np
import pytest
import xarray as xr

from NRSS_XRD import (
    Beam, CoherenceConvergenceError, CoherenceDomain, ConnectedTermination, Crystal, Diffraction,
    Experiment, FiniteDomain, Layer, LayerStack, LayeredScattering, Material, OpticalConstants,
    PreparedWindowEdits, ScatteringRegion, UnsupportedCoherenceModelError, read_netcdf,
)
from NRSS_XRD.backends import resolve_backend
from NRSS_XRD.results import write_netcdf


@pytest.fixture(params=["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def backend(request):
    return resolve_backend(request.param)


def test_overlap_pairs_preserve_signed_exchange(backend):
    from NRSS_XRD.coherence_window import _overlap_axis, _partial_path_axis

    width = 6.105928942
    first, second = .000073-3.7j, -.000082+3.6j
    with backend.context():
        xp = backend.xp
        first, second = xp.asarray([first,second],dtype=xp.complex128)
        fractions = xp.asarray([0.,.0387,.17,.28,.417,.44,.536,.6,.901])
        left, right = fractions[:,None], fractions[None,:]
        forward = _overlap_axis(xp,left-right,width,first,second,width,0.,257,8)
        exchanged = _overlap_axis(xp,right-left,width,second.conjugate(),first.conjugate(),0.,width,257,8)
        intervals = _partial_path_axis(xp,left,right,width,None,first,second,width,0.)
        arrays = [backend.to_host(values) for values in (forward,exchanged.conj(),intervals)]
    np.testing.assert_allclose(arrays[0],arrays[1],rtol=2e-16,atol=1e-16)
    np.testing.assert_allclose(arrays[0],arrays[2],rtol=1e-13,atol=5e-14)


def test_uniform_box_reference_has_exactly_zero_mean(backend):
    from NRSS_XRD.coherence_window import box_moments

    widths_nm = (.217, .129, .172)
    rng = np.random.default_rng(7129)
    fractional = rng.random((7, 3))
    values = rng.normal(size=(2, 2, 7, 4)) + 1j*rng.normal(size=(2, 2, 7, 4))
    rates = .006*rng.normal(size=(2, 2, 3)) + 1j*rng.normal(size=(2, 2, 3))
    random = CoherenceDomain(widths_nm).resolve(np.eye(3))
    partially_locked = CoherenceDomain(widths_nm, phase=(None, .3, None)).resolve(np.eye(3))

    def mean(box, reference):
        result = box_moments(backend, box, fractional, values, rates, reference=reference)
        return backend.to_host(result.mean_amplitude)

    np.testing.assert_array_equal(mean(random, "uniform"), np.zeros((2, 4)))
    assert np.linalg.norm(mean(random, None)) > 1.
    assert np.linalg.norm(mean(partially_locked, "uniform")) > 1e-3


def test_projected_whole_repeats_tie_and_metadata():
    a = np.array([[4., 2., 0.], [0., 4., 0.], [0., 0., 3.]])
    domain = FiniteDomain.from_lengths((10., None, 3.), a, counts=(None,2,None), origin_A=(1,2,3))
    assert tuple(domain.repeats) == (3,2,1)
    assert domain.sizing.realized_lengths_A[0] == 12.
    assert domain.sizing.repeat_origin_extents_A[0] == 8.
    assert domain.sizing.explicit_counts == (None,2,None)
    assert domain.provenance()["origin_A"] == [1.,2.,3.]
    below = FiniteDomain.from_lengths((np.nextafter(10.,0.), None, None), a, counts=(None,2,1))
    above = FiniteDomain.from_lengths((np.nextafter(10.,20.), None, None), a, counts=(None,2,1))
    assert tuple(below.repeats) == (2,2,1)
    assert tuple(above.repeats) == (3,2,1)
    direct = FiniteDomain.from_lengths((None,10.,None), a, counts=(1,None,1))
    normal = FiniteDomain.from_lengths((None,10.,None), a, counts=(1,None,1), directions=("a",(0,-2,0),"c"))
    assert tuple(direct.repeats) == (1,2,1)
    assert tuple(normal.repeats) == (1,3,1)
    assert normal.sizing.pitch_A[1] == 4.
    for lengths, counts, axis in [
        ((None,None,None),(1,1,None),("a","b","c")),
        ((1,None,None),(2,1,1),("a","b","c")),
        ((True,None,None),(None,1,1),("a","b","c")),
        ((1,None,None),(None,1,1),((1,1,0),"b","c")),
    ]:
        with pytest.raises((ValueError,TypeError)):
            FiniteDomain.from_lengths(lengths,a,counts=counts,directions=axis)


def _chain_model(crystal, domain, backend):
    energies = [2476., 2478., 2476.]
    opts = dict(domain=domain, f0_mode="as_tabulated")
    q = [[0.,0.,0.], [1.2,0.,0.], [-1.2,0.,0.]]
    return Diffraction(crystal, {1: Material(1,"carbon",OpticalConstants.constant(1+2j))},
                       {site:1 for site in crystal.site_ids}, {"Energies":energies},
                       experiment=Experiment.at_q(q, **opts), backend=backend.name)


def test_born_common_phase_reindex_and_netcdf(backend, tmp_path):
    cell = np.diag([2.,1.,1.])
    points = np.array([[.26,.4,.7],[.64,.3,.5]])
    domain = CoherenceDomain((.26,.1,.1), phase=(None,0,0))
    crystal = Crystal(points, site_ids=["C1","C2"], cell=cell, fractional=True)
    reindexed = Crystal(points+np.array([[2,-1,4],[-3,2,1]]), site_ids=crystal.site_ids, cell=cell, fractional=True)
    original = _chain_model(crystal,domain,backend).run()
    shifted = _chain_model(reindexed,domain,backend).run()
    assert original.energy_eV.values.tolist() == [2476.,2478.,2476.]
    np.testing.assert_allclose(original.C_window_per_window, shifted.C_window_per_window, atol=1e-12,rtol=1e-12)
    np.testing.assert_allclose(original.I_raw, original.C_window_per_window.real.values[...,0,0]/1.3)
    np.testing.assert_array_equal(original.I_raw.values[0],original.I_raw.values[2])
    assert original.valid.all()
    metadata = json.loads(original.attrs["provenance_json"])
    assert metadata["coherence"][0]["phase"] == [None,0,0]
    save = tmp_path/"coherence.nc"
    write_netcdf(original,save)
    xr.testing.assert_identical(original,read_netcdf(save))


def test_correlated_bulk_refinement_and_negative_budget(backend):
    lengths = (.325,.0005,.0005)
    k = np.array([0.,.37,np.pi,2*np.pi-.11])
    q = np.column_stack((k,np.zeros((len(k),2))))
    lattice = np.arange(-220,221)
    for env in ("gaussian","exponential"):
        row = CoherenceDomain(lengths, envelope=env)
        shape = -.5*(lattice/3.25)**2 if env == "gaussian" else -abs(lattice)/3.25
        expected = np.cos(k[:,None]*lattice) @ np.exp(shape)
        for suffix in ("pair","fast"):
            moments = row.born(np.eye(3), [[0,0,0]],q,[1.], backend=backend.name, method=f"{env}_{suffix}")
            measured = backend.to_host(moments.per_cell).real.ravel()
            np.testing.assert_allclose(measured,expected,atol=1e-13,rtol=1e-12)
            assert moments.per_window is None
            assert moments.diagnostics["absolute_tail_e2"] <= moments.diagnostics["target_tail_e2"]
    with pytest.raises(CoherenceConvergenceError,match="tail"):
        CoherenceDomain(lengths,envelope="gaussian").born(np.eye(3),[[0,0,0]],q,[1.],
                                                          backend=backend.name,max_lags=5)


def test_layered_coherence_and_connected_populations(backend):
    stack = LayerStack(Layer("air"),[Layer("film",thickness_nm=20.)],Layer("back"))
    beam = Beam.grazing(1.6,"s")
    rays = [beam.k_in * np.array([1.,1.,-1.])]
    plan = LayeredScattering(stack,2477.6,beam.k_in,rays,backend=backend.name)
    cell = np.diag([2.,1.,3.])
    crystal = Crystal([[.25,.2,.3],[.75,.7,.7]],site_ids=["C1","C2"],cell=cell,fractional=True)
    box = CoherenceDomain((.27,.1,.36))
    def window(depth):
        return ScatteringRegion.from_crystal("film",crystal,[1.,2.],domain=box,origin_A=(0,0,-depth))
    region=window(100.)
    _,_,_,first = plan.window_power(region,fields=beam.polarization,method="path_fast")
    assert first["executed"] == "path_fast"
    with pytest.raises(UnsupportedCoherenceModelError,match="vertex"):
        plan.window_statistics(window(0.))
    prepared = PreparedWindowEdits([plan],[[(region,), (window(50.),)]])
    states = np.stack([np.outer(beam.polarization,beam.polarization.conj())]*2)
    weights = [[.8,.2],[.1,.9]]
    a = prepared.run(weights,states,method="window_replay")
    b = prepared.run(weights,states,method="window_prepared")
    np.testing.assert_allclose(a.power,b.power,atol=1e-13,rtol=1e-12)
    analyzer = (0.,1.,.3)
    lab = PreparedWindowEdits([plan],[[(region,), (window(50.),)]],analyzer_basis=analyzer)
    powers = [plan.window_power(item,fields=beam.polarization,analyzer_basis=analyzer)[0]
              for item in (region,window(50.))]
    expected = np.einsum("ep,pra->era",weights,np.stack([backend.to_host(x)[...,0] for x in powers]))
    np.testing.assert_allclose(lab.run(weights,states).power[:,0],expected,atol=1e-13,rtol=1e-12)
    assert lab.scope != prepared.scope
    assert prepared.resident_bytes > 0
    prepared.release()
    with pytest.raises(ValueError,match="released"):
        prepared.run(weights,states)

    shifts = ConnectedTermination("shift",{"a":["C1"],"b":["C2"]},{"a":(0,0,0),"b":(1,0,0)})
    changed = shifts.apply(crystal)
    domain = FiniteDomain((4,1,1),cell,origin_A=(-3,0,0))
    groups = [ScatteringRegion.from_crystal("film",c,[1.,2.],domain=domain,origin_A=(0,0,-100.))
              for c in (crystal,changed)]
    mixtures = [[1,0],[.37,.63],[0,1]]
    a,am,_ = plan.termination_mixture(groups,mixtures,fields=beam.polarization,method="termination_loop")
    b,bm,_ = plan.termination_mixture(groups,mixtures,fields=beam.polarization,method="termination_batch")
    a,am,b,bm = map(backend.to_host,(a,am,b,bm))
    np.testing.assert_allclose(a,b,atol=1e-13,rtol=1e-12)
    np.testing.assert_allclose(am,bm,atol=1e-13,rtol=1e-12)
    np.testing.assert_array_equal(am[[0,2]],a)
    np.testing.assert_allclose(am[1],.37*a[0]+.63*a[1])
