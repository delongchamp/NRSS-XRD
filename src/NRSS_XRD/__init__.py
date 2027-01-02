"""Standalone tensor X-ray diffraction."""

from importlib.metadata import version

__version__ = version("NRSS-XRD")

from .backends import available_backends, get_backend_info, known_backends
from .aperture import PanelAperture
from .coherence import GaussianCoherence, binary_occupation_intensity, partially_coherent_intensity
from .coherence_window import CoherenceConvergenceError, CoherenceDomain, CoherenceMoments, UnsupportedCoherenceModelError
from .crystal import Crystal
from .diffraction import Diffraction, Material, PreparedDiffraction, SiteMap
from .experiments import Beam, Experiment
from .detector import DetectorPanel, reciprocal_detector
from .domains import FiniteDomain, PeakProfile
from .energy import EnergySchedule
from .ensemble import Ensemble, coherent_sum
from .finite_texture import layered_chart_powder, layered_depth_powder, layered_pose_paths
from .frames import ChemicalFrame, bond_frame, dft_axes, euler_zyz, plane_frame, topology_frame
from .azimuth import AzimuthResult, PreparedAzimuth
from .azimuth_convergence import AzimuthConvergenceError, PreparedAzimuthQuadrature
from .harmonics import PathPower, path_pair_intensity
from .illumination import IlluminationSchedule
from .instrument import DetectorResponse, reduce_scan_peak
from .isolated_lines import IsolatedLines
from .lattice_moments import LatticeMomentCache
from .layered_scattering import LayeredScattering, ScatteringRegion, UniformCell, layered_panel
from .layered_scan import PreparedLayeredScan, prepare_layered_scan
from .layers import Layer, LayerModes, LayerStack
from .pixel_integral import layered_pixel_integral
from .molecular import MolecularFrame, read_molecular_frames
from .optical_archive import copy_archive, write_archive, write_legacy_view
from .optics import OpticalConstants, atomic_f0
from .oop import LayeredPowder, OOPConvergence, OOPConvergenceError, OOPResult, OOPRule, PreparedContinuousOOP, PreparedOOPSweep
from .peak_reduction import reduce_peak_profile
from .powder import powder_debye
from .radial_aperture import PixelApertureGeometry, RadialAperture
from .reduction import reduce_panel, straight_path_absorption
from .reflections import ReflectionTable, select_reflections
from .results import DiffractionResult, read_netcdf, read_run_config, select_energy
from .sweeps import disjoint_mixtures, forward_sweep, sensitivity_rank, weighted_residuals
from .tensors import combine_tensors, dipole_moment, moment_from_Q, uniaxial_Q
from .texture import Powder2D, Texture, joint_tilt_directions
from .terminations import ConnectedTermination, layered_termination_series
from .window_edits import PreparedWindowEdits, WindowEditResult

__all__ = [
    "Beam", "Crystal", "Diffraction", "DiffractionResult", "Experiment", "Material",
    "OpticalConstants", "Powder2D", "PreparedDiffraction", "SiteMap", "Texture", "available_backends",
    "get_backend_info", "known_backends", "read_netcdf", "read_run_config", "select_energy",
    "ChemicalFrame", "bond_frame", "dft_axes", "euler_zyz", "plane_frame", "topology_frame",
    "combine_tensors", "dipole_moment", "moment_from_Q", "uniaxial_Q",
    "DetectorPanel", "FiniteDomain", "PeakProfile", "IsolatedLines", "PanelAperture", "reciprocal_detector", "powder_debye",
    "reduce_panel", "reduce_peak_profile", "straight_path_absorption",
    "Layer", "LayerModes", "LayerStack", "LayeredScattering", "ScatteringRegion", "UniformCell", "layered_panel", "layered_pixel_integral",
    "PreparedLayeredScan", "prepare_layered_scan",
    "DetectorResponse", "reduce_scan_peak",
    "LayeredPowder", "OOPConvergence", "OOPConvergenceError", "OOPResult", "OOPRule", "PreparedContinuousOOP",
    "PreparedOOPSweep",
    "layered_chart_powder", "layered_depth_powder", "layered_pose_paths",
    "PixelApertureGeometry", "RadialAperture",
    "AzimuthConvergenceError", "AzimuthResult", "PreparedAzimuth", "PreparedAzimuthQuadrature",
    "LatticeMomentCache", "PathPower", "path_pair_intensity",
    "Ensemble", "coherent_sum",
    "GaussianCoherence", "binary_occupation_intensity", "partially_coherent_intensity",
    "CoherenceDomain", "CoherenceMoments", "CoherenceConvergenceError", "UnsupportedCoherenceModelError",
    "ConnectedTermination", "PreparedWindowEdits", "WindowEditResult",
    "layered_termination_series",
    "MolecularFrame", "read_molecular_frames",
    "disjoint_mixtures", "forward_sweep", "sensitivity_rank", "weighted_residuals",
    "joint_tilt_directions",
    "EnergySchedule", "IlluminationSchedule", "ReflectionTable", "atomic_f0", "select_reflections",
    "copy_archive", "write_archive", "write_legacy_view",
]
