"""Run three physical slit approximations and report angular integrals in electron² sr."""

import argparse
import numpy as np

from NRSS_XRD import (
    Beam, DetectorPanel, EnergySchedule, IlluminationSchedule, Layer, LayerStack, RadialAperture,
    ScatteringRegion, prepare_layered_scan,
)


def main(backend):
    source = Beam.grazing(1.6, "s")
    illumination = IlluminationSchedule(source, EnergySchedule([2476., 2477.6, 2478.2, 2477.6]))
    panel = DetectorPanel((7, 3), (145., 0., 4.2), (.172, .172), u_hat=(0, 1, 0), v_hat=(0, 0, 1))
    stack = LayerStack(Layer("air"), [Layer("film", thickness_nm=100)], Layer("substrate"))
    sample = [ScatteringRegion("film", [[0., 0., -500.], [20., 5., -510.]], [1., .4+.12j])]
    for method in ("whole_pixel", "fractional", "resolved"):
        for fixed in (False, True):
            frame = dict(reference_energy_eV=2477.6, reference_k_in=source.k_in) if fixed else {}
            window = RadialAperture((.067, .072), method, **frame)
            report = prepare_layered_scan(stack, illumination, panel, sample, aperture=window).run(backend=backend)
            print(method, "fixed" if fixed else "moving", np.asarray(report.I_integral.sum(("v", "u")))[:, 0])
            assert report.I_integral.isel(scan=1).equals(report.I_integral.isel(scan=3).assign_coords(scan=1,
                energy_eV=2477.6, calibrated_eV=2477.6))
            window.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("numpy", "cupy"), default="numpy")
    main(parser.parse_args().backend)
