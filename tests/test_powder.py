"""Independent finite-object powder rays and detector measures."""

import numpy as np
import pytest
import xarray as xr
from scipy.special import j0

from NRSS_XRD import Beam, Crystal, Diffraction, Experiment, Material, OpticalConstants, Texture, read_netcdf
from NRSS_XRD.conventions import wavelength_A


def _diffraction(positions, factors, experiment, texture, backend, energies=(2400.,), beam=None):
    sites = [str(i) for i in range(len(positions))]
    material = {i+1: Material(i+1, label, OpticalConstants(None, f)) for i, (label, f) in
                enumerate(zip(sites, factors, strict=True))}
    return Diffraction(Crystal(positions, site_ids=sites), material, dict(zip(sites, material, strict=True)),
                       {"Energies": energies}, experiment=experiment, beam=beam, texture=texture, backend=backend)


def check_sector(backend, tmp_path):
    energies = [2400., 2450., 2400.]
    k = 2*np.pi/wavelength_A(energies[0])
    edges = [0, k, 2*k, 2.3*k]
    bins = [0, 3*np.pi/4, 2*np.pi]
    grid = Experiment.powder(edges, bins, azimuth_zero=[1, 0, 0], azimuth_order=14, f0_mode="as_tabulated")
    d = _diffraction([[0, 0, 0]], [1.], grid, Texture.single(), backend, energies)
    plan = d.prepare()
    assert d.prepare() is plan
    result = d.run()
    assert result.energy_eV.values.tolist() == energies
    np.testing.assert_array_equal(result.valid[0, -1], [False, False])
    assert np.isnan(result.I_integral.isel(scan=0, q_bin=-1)).all()
    np.testing.assert_allclose(result.solid_angle_sr.sum(("q_bin", "azimuth_bin")), 4*np.pi, atol=1e-14)
    np.testing.assert_allclose(result.solid_angle_sr.sum("q_bin")[:, 0]/(4*np.pi), 3/8)
    np.testing.assert_allclose(result.I_integral[0].sum().item(), 8*np.pi/3, atol=1e-13)
    # For e=+x, s projection is -sin(phi) and p projection is cos(theta)cos(phi).
    width = bins[1]
    s_integral = width/2 - np.sin(2*width)/4
    p_integral = width/2 + np.sin(2*width)/4
    np.testing.assert_allclose(result.I_analyzed_integral[0, :, 0, :, 0].sum("q_bin"),
                               [2*s_integral, 2*p_integral/3], atol=1e-12)
    refined = Experiment.powder([0, k/2, k, k*1.4, k*2.3], bins, azimuth_zero=[1, 0, 0],
                                radial_order=9, azimuth_order=18, f0_mode="as_tabulated")
    finer = _diffraction([[0, 0, 0]], [1.], refined, Texture.single(), backend, energies).run()
    np.testing.assert_allclose(result.I_analyzed_integral.sum("q_bin"), finer.I_analyzed_integral.sum("q_bin"),
                               atol=2e-13)
    path = tmp_path / "powder.nc"
    d.to_netcdf(path)
    xr.testing.assert_identical(read_netcdf(path), result)
    d.release_runtime()


def check_pairs(backend):
    rays = np.array([[0., .6, .8], [.8, 0., .6]])
    beam = Beam()
    experiment = Experiment.powder_rays(rays, f0_mode="as_tabulated")
    r = np.array([2., -1., 1.3])
    a, b = 1.2+.4j, -.7+.8j
    t2 = Texture.powder_2d(28)
    t3 = Texture.powder_3d(11, 20, 17)
    for dim, tex in ((2, t2), (3, t3)):
        d = _diffraction([[0, 0, 0], r], [a, b], experiment, tex, backend, beam=beam)
        ds = d.run()
        q = ds.q_lab_xyz[0].values
        corr = (j0(np.linalg.norm(q[:, :2], axis=1)*np.linalg.norm(r[:2]))*np.exp(1j*q[:, 2]*r[2])
                if dim == 2 else np.sinc(np.linalg.norm(q, axis=1)*np.linalg.norm(r)/np.pi))
        expected = (ds.analyzer_basis_xyz[..., 0].values**2
                    * (abs(a)**2 + abs(b)**2 + 2*(corr*a*b.conjugate()).real)[:, None])
        np.testing.assert_allclose(ds.I_analyzed[0, :, :, 0], expected, atol=2e-10, rtol=1e-9)
    dipole = np.diag([1., 0., 0.])
    d = _diffraction([[0, 0, 0]], [dipole], experiment, Texture.powder_3d(5, 8, 8), backend, beam=beam)
    ds = d.run()
    expected = (1 + 2*ds.analyzer_basis_xyz[..., 0].values**2)/15
    np.testing.assert_allclose(ds.I_analyzed[0, :, :, 0], expected, atol=2e-13)
    masked = Texture(t2.rotations, weights=t2.weights, valid=np.zeros(len(t2.weights), bool))
    ds = _diffraction([[0, 0, 0]], [1.], experiment, masked, backend).run()
    assert not ds.valid.values.any() and np.isnan(ds.I_analyzed.values).all()


def test_powder_sector(tmp_path):
    check_sector("numpy", tmp_path)


def test_powder_pair_controls():
    check_pairs("numpy")


@pytest.mark.gpu
def test_powder_cuda(tmp_path):
    check_sector("cupy", tmp_path)
    check_pairs("cupy")
