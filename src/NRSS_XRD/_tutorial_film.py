"""Synthetic oblique film inputs shared by the energy and detector lessons."""

from importlib.resources import as_file, files

import numpy as np

from .conventions import wavelength_A
from .crystal import Crystal
from .detector import DetectorPanel
from .domains import FiniteDomain
from .energy import EnergySchedule
from .experiments import Beam
from .illumination import IlluminationSchedule
from .instrument import DetectorResponse
from .layered_scattering import ScatteringRegion
from .layers import Layer, LayerStack
from .optics import OpticalConstants


NOMINAL_EV = 2477.6


def film_inputs():
    """Return a fixed stack, joint illumination, panel and synthetic donor."""
    fixture = files("NRSS_XRD").joinpath("data/tutorials/fixtures/oblique.cif")
    with as_file(fixture) as cif:
        structure = Crystal.from_cif(cif, x_hkl=[1, 0, 0], z_uvw=[0, 0, 1])
    domain = FiniteDomain((1, 1, 16), structure.cell_A, origin_A=-7.5*structure.cell_A[:, 2])
    beam = Beam.grazing(1.6, "p")
    energy = EnergySchedule([2476., NOMINAL_EV, 2478.2, NOMINAL_EV], bandwidth_sigma_eV=.025, quadrature_order=2)
    illumination = IlluminationSchedule.gaussian(beam, energy, sigma_rad=[.0001, 0.], order=2)
    constants = OpticalConstants(None, 4e-5 + 8e-7j, scope="bulk", quantity="index_decrement")
    stack = LayerStack(Layer("air"), [Layer("film", constants, thickness_nm=100)], Layer("back"))
    reciprocal = 2*np.pi/np.linalg.norm(structure.cell_A[:, 2])
    exit_z = reciprocal*wavelength_A(NOMINAL_EV)/(2*np.pi) + beam.k_in[2]
    panel = DetectorPanel((1, 29), [145., 0., 145*exit_z/np.sqrt(1-exit_z**2)], [.64, .64],
                          u_hat=[0, 0, 1], v_hat=[0, -1, 0])

    def members(energy_eV):
        factors = [6.-.13j, 13.+.3*(energy_eV-NOMINAL_EV)-.6j]
        return [ScatteringRegion.from_crystal("film", structure, factors, domain=domain, origin_A=[0, 0, -500.])]

    return stack, illumination, panel, members, reciprocal


def detector_settings():
    """Return illustrative response and repeated matched-exposure dose settings."""
    detector = DetectorResponse(fluorescence=4e-7, psf=[[.1, .75, .1]], efficiency=.83,
                                throughput=.89, readout_background=.015,
                                counts_per_photon_electron2_sr=.1)
    dose = dict(exposure_s=[1., 1.25, .9, 1.25], sample_length_mm=4.,
                beam_height_mm=.1, photon_flux_hz=1e6, absorption_fraction=.11)
    return detector, dose
