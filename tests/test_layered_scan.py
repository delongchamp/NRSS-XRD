"""Ordered illumination node preflight and installed scan reductions."""

import numpy as np
import pytest
import xarray as xr

from NRSS_XRD import (Beam, DetectorPanel, EnergySchedule, IlluminationSchedule, Layer, LayerStack,
                      ScatteringRegion, layered_panel, prepare_layered_scan, read_netcdf)
from NRSS_XRD.results import write_netcdf


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_ordered_layered_scan_with_missing_donor(backend, tmp_path):
    stack = LayerStack(Layer("air"), [Layer("film", thickness_nm=80)], Layer("back"))
    beam = Beam.grazing(1.6)
    illumination = IlluminationSchedule(beam, EnergySchedule([2477., 2478., 2477.]),
                                        joint_energy_offsets_eV=[-.1, .15],
                                        angular_offsets_rad=[[.001, -.002], [-.002, .001]], weights=[4, 1])
    panel = DetectorPanel((2, 3), [140, 0, 30], [.2, .4], u_hat=[0, 1, 0], v_hat=[0, 0, 1])

    def members(energy):
        if energy == 2478.15:
            raise KeyError("sulfur response")
        f = 1 + energy - 2477.
        return [ScatteringRegion("film", [[0, 0, 0], [1, 2, 3]], [f, 1j], origin_A=[0, 0, -400])]

    with pytest.raises(ValueError, match="scan 1, node 1, 2478.15 eV.*sulfur"):
        prepare_layered_scan(stack, illumination, panel, members)
    plan = prepare_layered_scan(stack, illumination, panel, members, missing="mask")
    expected = sum(w*layered_panel(stack, [e], illumination.beam_at(0, i), panel, members(e), backend=backend)
                   .I_analyzed.values[0] for i, (w, e) in enumerate(zip(illumination.weights[0], illumination.nodes_eV[0], strict=True)))
    actual = plan.run(backend=backend)
    np.testing.assert_allclose(actual.I_analyzed[0], expected, atol=1e-13)
    np.testing.assert_array_equal(actual.I_analyzed[0], actual.I_analyzed[2])
    np.testing.assert_allclose(actual.coverage[1], .8, atol=1e-15)
    assert np.isnan(actual.I_node_analyzed.values[1, 1]).all()
    assert actual.energy_eV.values.tolist() == [2477., 2478., 2477.]
    path = tmp_path / "scan.nc"
    write_netcdf(actual, path)
    xr.testing.assert_identical(read_netcdf(path), actual)


def test_unused_geometry_does_not_sample_optics_or_sites():
    stack = LayerStack(Layer("air"), [Layer("film", thickness_nm=80)], Layer("back"))
    illumination = IlluminationSchedule(Beam.grazing(1.6), EnergySchedule([2400.]))
    below = DetectorPanel((1, 1), [140., 0., -4.], [.2, .4], u_hat=[0, 1, 0], v_hat=[0, 0, 1])

    def forbidden(_):
        raise AssertionError("empty geometric support attempted to use a site donor")

    for pixel in (False, True):
        prepared = prepare_layered_scan(stack, illumination, below, forbidden, pixel_integral=pixel)
        assert prepared.preflight.node_status.item() == "geometric support absent"
        result = prepared.run()
        assert not result.valid.item() and np.isnan(result.I_analyzed).all()


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_scan_support_distinguishes_inactive_centers_and_clipped_footprints(backend):
    stack = LayerStack(Layer("air"), [Layer("film", thickness_nm=80)], Layer("back"))
    illumination = IlluminationSchedule(Beam.grazing(1.6), EnergySchedule([2401., 2400., 2401.]))
    detector = DetectorPanel((2, 2), [140., 0., .15], [.25, .4], u_hat=[0, 1, 0], v_hat=[0, 0, 1],
                             mask=[[True, False], [False, True]])
    seen = []

    def members(energy):
        seen.append(energy)
        return [ScatteringRegion("film", [[0, 0, -400]], [1.])]

    # The live lower pixel crosses the horizon. The upper center is
    # detector-active but excluded by the reporting ROI.
    roi = [[True, True], [False, False]]
    for integrated in (False, True):
        seen.clear()
        plan = prepare_layered_scan(stack, illumination, detector, members, roi=roi, pixel_integral=integrated)
        np.testing.assert_array_equal(plan.preflight.expected_live_pixel_centers, 0)
        actual = plan.run(backend=backend)
        if integrated:
            assert seen == [2401., 2400., 2401.]
            np.testing.assert_array_equal(plan.preflight.expected_live_pixel_footprints, 1)
            assert actual.valid.values[:, 0, 1].all()
            assert not actual.valid.values[:, 1].any()
        else:
            assert seen == []
            assert not actual.valid.any()
            assert np.isnan(actual.I_analyzed).all()
