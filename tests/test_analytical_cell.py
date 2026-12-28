"""Check opt-in volume subtraction against literal discrete quadrature."""

from itertools import product

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from NRSS_XRD import Beam, Crystal, FiniteDomain, Layer, LayerStack, LayeredScattering
from NRSS_XRD import OpticalConstants, ScatteringRegion, UniformCell, atomic_f0


def matched_cell(backend):
    energy = 2477.6
    optical = OpticalConstants(None, 6e-5+2e-5j, scope="bulk", quantity="index_decrement")
    stack = LayerStack(Layer("air"), [Layer("film", optical, thickness_nm=100.)], Layer("substrate"))
    beam = Beam.grazing(1.6, "s")
    rays = np.array([[.97, .02, .13], [.82, -.31, .48], [.98, .01, .009]])
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    edges = np.array([[5., 1.3, .8], [0., 4.6, .6], [0., 0., 3.9]])
    center = np.array([1.2, -2.3, .4])
    positions = center + np.array([[.25, -.31, .17], [-.13, .27, -.32], [.35, .12, .22]]) @ edges.T
    crystal = Crystal(positions, occupancy=[.6, .8, .3])
    f = np.array([
        [[1., .5j, .2], [.5j, 2., .3j], [.2, .3j, 3.]],
        [[4., .3, -.6j], [.3, 2., .7], [-.6j, .7, .1]],
        [[2., -.8, .4j], [-.8, .3, .55], [.4j, .55, 1.]],
    ])
    lattice = np.diag([7., 5., 6.])
    domain = FiniteDomain((2, 2, 2), lattice, origin_A=[-3., .5, -4.])
    rotation = Rotation.from_euler("xyz", [.41, -.17, .23]).as_matrix()
    origin = [.4, -.9, -460.]
    terms = {"C": [1., 0., .3], "S": [.2, 1., 0.]}
    ref = .25
    cell = UniformCell(edges, center_A=center)
    region = ScatteringRegion.from_crystal("film", crystal, f, uniform_cell=cell, domain=domain,
                                           rotation=rotation, origin_A=origin, elastic_terms=terms,
                                           elastic_reference_Ainv=ref)
    direct = LayeredScattering(stack, energy, beam.k_in, rays, backend=backend, recipe="direct")
    compact = LayeredScattering(stack, energy, beam.k_in, rays, backend=backend, recipe="compact")
    observations = [plan.backend.to_host(plan.jones(region, return_paths=True)) for plan in (direct, compact)]
    observations.append(direct.backend.to_host(direct.jones_momentum(region)))

    grid, weight = np.polynomial.legendre.leggauss(16)
    ix = np.asarray(list(product(range(len(grid)), repeat=3)))
    points = center + .5*grid[ix] @ edges.T
    mass = (.5*weight[ix]).prod(axis=1)
    expanded = np.vstack([positions, points])
    for i, ray in enumerate(rays):
        q = np.linalg.norm(direct.q_lab_Ainv[i])
        tensor = f + sum((atomic_f0(k, q)-atomic_f0(k, ref))*np.asarray(w)
                         for k, w in terms.items())[:, None, None]*np.eye(3)
        occupied = tensor*crystal.occupancy[:, None, None]
        signed = np.concatenate([occupied, -mass[:, None, None]*occupied.sum(axis=0)])
        literal = ScatteringRegion.from_crystal("film", Crystal(expanded), signed, domain=domain,
                                                rotation=rotation, origin_A=origin)
        reference = LayeredScattering(stack, energy, beam.k_in, ray).jones(literal, return_paths=True)[0]
        for observed in observations:
            np.testing.assert_allclose(observed[i], reference, rtol=7e-11, atol=3e-12)
    assert region.site_count == 24 and len(region.materialize()[0]) == 24
    with pytest.raises(ValueError, match="WRITEABLE"):
        cell.edges_A.flags.writeable = True


def test_analytical_cell_cpu():
    matched_cell("numpy")


@pytest.mark.gpu
def test_analytical_cell_cuda():
    matched_cell("cupy")


def test_cell_corners_and_scope():
    stack = LayerStack(Layer("air"), [Layer("film", thickness_nm=2.)], Layer("back"))
    beam = Beam.grazing(1.6, "s")
    plan = LayeredScattering(stack, 2477.6, beam.k_in, beam.k_in*[1., 1., -1.])
    region = ScatteringRegion("film", [[0., 0., -1.]], [1.],
                              uniform_cell=UniformCell(np.eye(3)*4, center_A=(0., 0., -1.)))
    with pytest.raises(ValueError, match="uniform cell.*outside"):
        plan.jones(region)
    first, second = [
        ScatteringRegion("film", [[0., 0., -3.]], [1.],
                         uniform_cell=UniformCell(np.eye(3)*4, center_A=(0., 0., -3.+delta)))
        for delta in (0., .1)
    ]
    assert plan.jones_recipe_scope(first) != plan.jones_recipe_scope(second)
    assert not np.array_equal(plan.jones(first), plan.jones(second))


def test_strong_attenuation_anchors_the_cell_at_the_front():
    energy = 2477.6
    optical = OpticalConstants(None, .04+.12j, scope="bulk", quantity="index_decrement")
    stack = LayerStack(Layer("air"), [Layer("film", optical, thickness_nm=6000.)], Layer("back"))
    beam = Beam.grazing(7., "s")
    ray = beam.k_in*[1., 1., -1.]
    plan = LayeredScattering(stack, energy, beam.k_in, ray, recipe="compact")
    half_depth = 24000.
    extent = np.diag([2., 4., 2*half_depth])
    region = ScatteringRegion("film", [[0., 0., -1.]], [2.],
                              uniform_cell=UniformCell(extent, center_A=(0., 0., -half_depth)))
    observed = plan.jones(region, return_paths=True)
    depth = 2*plan._modes_in[0].depth_wave_number_Ainv[1]
    incoming, outgoing = plan._fields("film", np.array([0.]), paths=True)
    physical = 2*(outgoing[0, 0, 0, 0] @ incoming[0, 0, 0])
    expected = physical*(np.exp(1j*depth)-np.expm1(1j*depth*2*half_depth)/(1j*depth*2*half_depth))
    assert np.isfinite(observed).all()
    np.testing.assert_allclose(observed[0, 0, 0, 0, 0], expected, rtol=1e-11, atol=1e-12)
