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
from .detector import DetectorPanel, reciprocal_detector
from .energy import EnergySchedule
from .frames import ChemicalFrame, bond_frame, dft_axes, euler_zyz, plane_frame, topology_frame
from .optical_archive import copy_archive, write_archive, write_legacy_view
from .optics import atomic_f0
from .reflections import ReflectionTable, select_reflections
from .results import read_netcdf, read_run_config, select_energy
from .tensors import combine_tensors, dipole_moment, moment_from_Q, uniaxial_Q

__all__ = [
    "Beam", "Crystal", "Diffraction", "DiffractionResult", "Experiment", "Material",
    "OpticalConstants", "PreparedDiffraction", "SiteMap", "Texture", "available_backends",
    "get_backend_info", "known_backends", "read_netcdf", "read_run_config", "select_energy",
    "ChemicalFrame", "bond_frame", "dft_axes", "euler_zyz", "plane_frame", "topology_frame",
    "combine_tensors", "dipole_moment", "moment_from_Q", "uniaxial_Q",
    "DetectorPanel", "reciprocal_detector",
    "EnergySchedule", "ReflectionTable", "atomic_f0", "select_reflections", "copy_archive", "write_archive", "write_legacy_view",
]
