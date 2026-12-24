"""Verify clipped pixel integration independently on its rectangular footprint."""

import numpy as np
from numpy.polynomial.legendre import leggauss
import pytest
import xarray as xr

from NRSS_XRD import (Beam, DetectorPanel, Layer, LayerStack, LayeredScattering, ScatteringRegion, layered_panel,
                      layered_pixel_integral, read_netcdf, reduce_panel)
from NRSS_XRD.results import write_netcdf
from test_layers import index_layer


def check(backend, tmp_path):
    stack = LayerStack(Layer("air"),[index_layer("film",4e-5+2e-6j,thickness_nm=100)],
                       index_layer("back",9e-5+3e-6j))
    beam = Beam.grazing(1.6,"p")
    region = ScatteringRegion("film",[[0,0,-500],[5,13,-507]],[1.3,3.2])
    energy = 2477.6
    panel = DetectorPanel((1,3),[145.,2.,-.02],[.17,.17],u_hat=[0,1,0],v_hat=[0,0,1],
                          mask=[[False,False,True]])
    roi = np.array([[False,True,True]])
    z = layered_pixel_integral(stack,[energy],beam,panel,[region],roi=roi,backend=backend)
    assert not z.valid[0,0,0] and z.valid[0,0,1] and not z.valid[0,0,2]
    np.testing.assert_allclose(z.pixel_valid_area_fraction[0,1], .065/.17)
    assert z.I_pixel_solid_angle.attrs["units"] == "electron^2 sr"
    nodes, w = leggauss(48)
    y, height = np.meshgrid(2.+.085*nodes, .065*(nodes+1)/2)
    points = np.stack((np.full(y.shape,145.),y,height),axis=-1).reshape(-1,3)
    norm = np.linalg.norm(points,axis=1)
    b = LayeredScattering(stack,energy,beam.k_in,points/norm[:,None])
    power = b.intensity(b.jones(region),fields=beam.fields([0.])).sum(axis=1)
    reference = float(np.dot((w[:,None]*w[None,:]).ravel()*.085*.065/2 * 145./norm**3,power[:,0]))
    np.testing.assert_allclose(z.I_pixel_solid_angle.values[0,0,1,0],reference,rtol=1e-7)
    np.testing.assert_allclose(reduce_panel(z).I_roi.values.item(),reference,rtol=1e-7)
    assert not layered_panel(stack,[energy],beam,panel,[region],roi=roi).valid.any()
    path = tmp_path/"pixels.nc"
    write_netcdf(z,path)
    xr.testing.assert_identical(z,read_netcdf(path))
    limited = layered_pixel_integral(stack,[energy],beam,panel,[region],roi=roi,rtol=1e-16,
                                      atol_electron2_sr=0.,max_order=3)
    if not limited.pixel_resolved[0,0,1]:
        assert np.isnan(limited.I_pixel_solid_angle[0,0,1]).all()
        with pytest.raises(ValueError,match="unresolved"):
            reduce_panel(limited)


def test_layered_pixel_integral(tmp_path):
    check("numpy",tmp_path)


@pytest.mark.gpu
def test_layered_pixel_integral_cuda(tmp_path):
    check("cupy",tmp_path)
