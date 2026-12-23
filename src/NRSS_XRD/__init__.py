"""Standalone tensor X-ray diffraction."""

from importlib.metadata import version

__version__ = version("NRSS-XRD")

from .backends import available_backends, get_backend_info, known_backends
from .diffraction import (
    Beam,
    Crystal,
    Diffraction,
    DiffractionResult,
    Experiment,
    Material,
    OpticalConstants,
    PreparedDiffraction,
    SiteMap,
    Texture,
)
from .results import read_netcdf, read_run_config, select_energy

__all__ = [
    "Beam", "Crystal", "Diffraction", "DiffractionResult", "Experiment", "Material",
    "OpticalConstants", "PreparedDiffraction", "SiteMap", "Texture", "available_backends",
    "get_backend_info", "known_backends", "read_netcdf", "read_run_config", "select_energy",
]
