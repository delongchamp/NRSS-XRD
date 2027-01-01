"""Immutable experiment descriptions and fixed laboratory polarization."""

from dataclasses import dataclass
from typing import Literal
import warnings

import numpy as np

from .aperture import PanelAperture
from .coherence_window import CoherenceDomain, UnsupportedCoherenceModelError
from .conventions import frozen, real_array, reciprocal_A, unit_vector
from .domains import FiniteDomain
from .isolated_lines import IsolatedLines
from .polarization import analyzer_reference, analyzer_weights, coherency_matrices, polarization_vectors
from .powder import PowderGrid
from .texture import Texture


@dataclass(frozen=True, slots=True, eq=False, init=False)
class Beam:
    """Incident propagation and transverse polarization in lab XYZ.

    Provide one Jones ``polarization`` vector of length 3, a batch of
    ``fields`` of shape (incident, 3), or transverse positive-semidefinite
    ``coherency`` matrices of shape (incident, 3, 3). Jones states describe
    coherent fields. A coherency can represent partial polarization and
    is contracted directly in intensity. Both explicit modes retain an
    ``incident`` axis and require the single default EAngleRotation.
    ``k_in`` is a unit propagation direction. Polarization is normalized
    and follows the exp(-i ωt) convention.
    """

    k_in: np.ndarray
    polarization: np.ndarray | None
    explicit_fields: np.ndarray | None
    coherencies: np.ndarray | None

    def __init__(self, k_in=(0, 0, 1), polarization=None, *, fields=None, coherency=None):
        direction = frozen(unit_vector(k_in, "k_in"))
        if sum(value is not None for value in (polarization, fields, coherency)) > 1:
            raise ValueError("select one of polarization, fields and coherency")
        reference, fixed, density = None, None, None
        if fields is not None:
            fixed = polarization_vectors(direction, fields)
        elif coherency is not None:
            density = coherency_matrices(direction, coherency)
        else:
            state = (1, 0, 0) if polarization is None else polarization
            reference = polarization_vectors(direction, state)
            if len(reference) != 1:
                raise ValueError("polarization must be one Cartesian vector; use fields for multiple vectors")
            reference = reference[0]
        object.__setattr__(self, "k_in", direction)
        object.__setattr__(self, "polarization", reference)
        object.__setattr__(self, "explicit_fields", fixed)
        object.__setattr__(self, "coherencies", density)

    @classmethod
    def grazing(cls, incidence_deg, polarization="s"):
        """Set incidence below the film plane in +x with s along +y."""
        angle = real_array(incidence_deg, "incidence_deg")
        if angle.ndim != 0 or not 0 <= angle <= 90:
            raise ValueError("incidence_deg must be between 0 and 90 degrees")
        alpha = np.deg2rad(angle)
        direction = (np.cos(alpha), 0, -np.sin(alpha))
        s = (0, 1, 0)
        if polarization == "s":
            return cls(direction, s)
        if polarization == "p":
            return cls(direction, np.cross(s, direction))
        raise ValueError("polarization must be 's' or 'p'")

    def fields(self, angles_deg):
        """Rotate the Jones field actively around k_in for each scan-independent channel."""
        if self.explicit_fields is not None or self.coherencies is not None:
            if np.any(np.asarray(angles_deg) != 0) or len(angles_deg) != 1:
                raise ValueError("explicit fields or coherencies require the single-angle default EAngleRotation")
            return self.explicit_fields
        angle = np.deg2rad(angles_deg)
        return np.cos(angle)[:, None] * self.polarization + np.sin(angle)[:, None] * np.cross(
            self.k_in, self.polarization
        )


def signed_indices(hkl):
    """Normalize a non-empty list of signed, integer Miller indices."""
    indices = np.atleast_2d(real_array(hkl, "hkl"))
    if indices.ndim != 2 or indices.shape[1] != 3 or not len(indices):
        raise ValueError("hkl must have shape (N, 3)")
    if np.any(indices != np.rint(indices)) or np.any(np.abs(indices) >= 2**63):
        raise ValueError("hkl must contain signed integers in int64 range")
    return frozen(indices.astype(np.int64))


@dataclass(frozen=True, slots=True, eq=False)
class Experiment:
    """An observable and its required reciprocal-space samples."""

    observable: str
    solver: str = "born"
    q_xyz: np.ndarray | None = None
    hkl: np.ndarray | None = None
    roll_zero_uvw: np.ndarray | None = None
    f0_mode: str = "finite_q"
    plane_direction: np.ndarray | None = None
    analyzer_weights: np.ndarray | None = None
    normalize_at_eV: float | None = None
    apply_displacements: bool = True
    roll_angles_deg: np.ndarray | None = None
    roll_weights: np.ndarray | None = None
    roll_method: str = "explicit"
    panel: object | None = None
    roi: np.ndarray | None = None
    specimen_rotation: np.ndarray | None = None
    domain: FiniteDomain | CoherenceDomain | None = None
    analyzer_basis: str | np.ndarray | None = None
    friedel_weight: float | None | Literal["auto"] = "auto"
    powder_grid: PowderGrid | None = None
    lines: IsolatedLines | None = None
    aperture: PanelAperture | None = None

    def __post_init__(self):
        weight = self.friedel_weight
        if isinstance(weight, str) and weight == "auto":
            weight = 0.5 if self.observable == "track_bragg" else None
        if weight is not None:
            if self.observable != "track_bragg":
                raise ValueError("friedel_weight applies only to track_bragg")
            weight = real_array(weight, "friedel_weight")
            if weight.ndim or not 0 <= weight <= 1:
                raise ValueError("friedel_weight must be a scalar in [0, 1] or None for signed scans")
            weight = float(weight)
        object.__setattr__(self, "friedel_weight", weight)
        if not isinstance(self.apply_displacements, (bool, np.bool_)):
            raise ValueError("apply_displacements must be boolean")
        if self.f0_mode not in ("finite_q", "forward", "as_tabulated"):
            raise ValueError("f0_mode must be finite_q, forward or as_tabulated")
        if self.solver != "born":
            raise ValueError("solver must be 'born' for direct structure factors")
        if self.roll_method not in ("explicit", "harmonic", "auto"):
            raise ValueError("roll_method must be explicit, harmonic or auto")
        if self.observable != "track_bragg" and (self.roll_angles_deg is not None or self.roll_weights is not None or self.roll_method != "explicit"):
            raise ValueError("roll quadrature requires a tracked reflection")
        if self.domain is not None and not isinstance(self.domain, (FiniteDomain, CoherenceDomain)):
            raise TypeError("domain must be a FiniteDomain or CoherenceDomain")
        if isinstance(self.domain, CoherenceDomain) and self.observable not in ("at_q", "structure_factors"):
            raise UnsupportedCoherenceModelError("use ordered q or hkl for this Born coherence request; "
                                                 "fixed-stack scans accept a window on ScatteringRegion")
        if self.lines is not None:
            if not isinstance(self.lines, IsolatedLines):
                raise TypeError("lines must be an IsolatedLines")
            if self.observable not in ("fixed_panel", "powder") or self.domain is not None:
                raise ValueError("isolated lines require a laboratory aperture and no coherent domain")
        if self.aperture is not None:
            if not isinstance(self.aperture, PanelAperture):
                raise TypeError("aperture must be a PanelAperture")
            if self.observable == "fixed_panel":
                if self.panel is not self.aperture.panel or self.roi is not None or self.lines is None:
                    raise ValueError("panel aperture uses the same panel, its own ROI and isolated-line integration")
            elif (self.observable != "powder" or not isinstance(self.powder_grid, PowderGrid)
                  or self.powder_grid.radial is None):
                raise ValueError("aperture requires a panel or binned powder observable")
        if self.observable != "fixed_panel" and (self.panel is not None or self.roi is not None):
            raise ValueError("panel and roi require a fixed panel")
        if self.observable not in ("fixed_panel", "powder") and self.specimen_rotation is not None:
            raise ValueError("specimen_rotation requires a laboratory aperture")
        if self.observable != "powder" and self.powder_grid is not None:
            raise ValueError("powder_grid requires a powder observable")
        if self.observable == "at_q":
            if self.q_xyz is None or self.hkl is not None or self.roll_zero_uvw is not None:
                raise ValueError("at_q requires q_xyz")
            q = np.atleast_2d(real_array(self.q_xyz, "q_xyz"))
            if q.ndim != 2 or q.shape[1] != 3 or not len(q):
                raise ValueError("q_xyz must have shape (N, 3)")
            object.__setattr__(self, "q_xyz", frozen(q))
        elif self.observable in ("structure_factors", "track_bragg"):
            if self.hkl is None or self.q_xyz is not None:
                raise ValueError(f"{self.observable} requires hkl")
            object.__setattr__(self, "hkl", signed_indices(self.hkl))
            if np.any(np.all(self.hkl == 0, axis=1)):
                raise ValueError("hkl=(0, 0, 0) has no reflection; use at_q for the forward factor")
            if self.observable == "track_bragg":
                if self.friedel_weight is not None:
                    # Select exactly one representative per pair in input order.
                    # Keep different orders, even when they have the same spacing.
                    representatives = {}
                    for row in self.hkl:
                        if tuple(-row) not in representatives:
                            representatives.setdefault(tuple(row), row)
                    if len(representatives) < len(self.hkl):
                        warnings.warn(
                            "Repeated reflections or Friedel mates grouped by first occurrence. "
                            "Use friedel_weight=None for separate signed rows.",
                            UserWarning, stacklevel=3,
                        )
                        object.__setattr__(self, "hkl", frozen(list(representatives.values())))
                object.__setattr__(self, "roll_zero_uvw", frozen(unit_vector(self.roll_zero_uvw, "roll_zero_uvw")))
                angles = np.atleast_1d(real_array(
                    [0.] if self.roll_angles_deg is None else self.roll_angles_deg, "roll_angles_deg",
                ))
                roll_weights = np.ones(angles.shape) if self.roll_weights is None else real_array(self.roll_weights, "roll_weights")
                total = roll_weights.sum()
                if (
                    angles.ndim != 1 or not len(angles) or roll_weights.shape != angles.shape
                    or np.any(roll_weights < 0) or not np.isfinite(total) or total <= 0
                ):
                    raise ValueError("roll_angles_deg requires a nonempty vector with nonnegative finite roll masses")
                object.__setattr__(self, "roll_angles_deg", frozen(angles))
                object.__setattr__(self, "roll_weights", frozen(roll_weights / total))
                if self.plane_direction is not None:
                    object.__setattr__(self, "plane_direction", frozen(unit_vector(self.plane_direction, "plane_direction")))
        elif self.observable == "fixed_panel":
            from .detector import DetectorPanel

            if not isinstance(self.panel, DetectorPanel) or self.q_xyz is not None or self.hkl is not None:
                raise ValueError("fixed_panel requires a DetectorPanel")
            if self.roi is not None:
                roi = np.asarray(self.roi)
                if roi.shape != self.panel.shape or roi.dtype.kind != "b":
                    raise ValueError("roi must be a boolean array with the detector shape")
                object.__setattr__(self, "roi", frozen(roi))
            object.__setattr__(self, "specimen_rotation", Texture.single(self.specimen_rotation).rotation)
        elif self.observable == "powder":
            if not isinstance(self.powder_grid, PowderGrid) or self.q_xyz is not None or self.hkl is not None:
                raise ValueError("powder requires radial and azimuth bins or explicit outgoing directions")
            object.__setattr__(self, "specimen_rotation", Texture.single(self.specimen_rotation).rotation)
        else:
            raise ValueError(f"unknown experiment observable {self.observable!r}")
        if self.observable in ("track_bragg", "fixed_panel", "powder"):
            object.__setattr__(self, "analyzer_basis", analyzer_reference(self.analyzer_basis))
            weights = (1, 1) if self.analyzer_weights is None else self.analyzer_weights
            object.__setattr__(self, "analyzer_weights", analyzer_weights(weights))
            if self.normalize_at_eV is not None:
                normalizer = real_array(self.normalize_at_eV, "normalize_at_eV")
                if normalizer.ndim != 0 or normalizer <= 0:
                    raise ValueError("normalize_at_eV must be a positive energy")
                object.__setattr__(self, "normalize_at_eV", float(normalizer))
        elif self.analyzer_basis is not None:
            raise ValueError("analyzer_basis requires a laboratory observable")

    @property
    def signed_hkl(self):
        """Return the solve order, interleaving each paired index with its negative."""
        if self.friedel_weight is None:
            return self.hkl
        return frozen(np.stack([self.hkl, -self.hkl], axis=1).reshape(-1, 3))

    @classmethod
    def at_q(cls, q_xyz, *, unit="A^-1", solver="born", f0_mode="finite_q", apply_displacements=True, domain=None):
        """Evaluate the amplitude at signed Cartesian q in crystal coordinates.

        Give a row or an ordered array of shape (ray, 3). The default unit is
        angular Å⁻¹ and the phase is ``exp(-i q·r)``. The amplitude can include
        the forward point, finite repeats and displacement corrections.
        ``f0_mode="as_tabulated"`` uses the supplied factors directly.
        The result keeps the requested q order along ``ray``.
        """
        return cls("at_q", solver, reciprocal_A(q_xyz, unit), f0_mode=f0_mode, apply_displacements=apply_displacements, domain=domain)

    @classmethod
    def structure_factors(cls, hkl, *, solver="born", f0_mode="finite_q", apply_displacements=True, domain=None):
        """Evaluate amplitudes at nonzero signed Miller indices of a periodic crystal.

        Give one integer triple or ordered rows of shape (reflection, 3). Direct
        cell vectors are columns in Å and determine q in angular Å⁻¹. Both signs,
        duplicate rows and request order are preserved. Complex amplitudes in e
        and powers in e² retain the ``reflection`` axis. Use :meth:`at_q` for the
        forward factor.
        """
        return cls("structure_factors", solver, hkl=hkl, f0_mode=f0_mode, apply_displacements=apply_displacements, domain=domain)

    @classmethod
    def track_bragg(
        cls, hkl, *, roll_zero_uvw, plane_direction=None, analyzer_weights=None,
        normalize_at_eV=None, solver="born", f0_mode="finite_q", apply_displacements=True,
        roll_angles_deg=None, roll_weights=None, roll_method="auto", domain=None, analyzer_basis=None,
        friedel_weight=0.5,
    ):
        """Track reflections in a fixed laboratory scattering plane.

        By default two equally populated grains bring hkl and -hkl onto
        the same outgoing ray. Set ``friedel_weight=w`` to give the first
        listed member weight w and its opposite 1-w. Repeated pairs yield
        one row. The same roll distribution applies about each signed pole.
        ``I_signed`` retains the two projected powers on ``friedel_sign``.
        ``I_raw`` and ``I_analyzed`` mix powers before energy normalization.
        Amplitudes and poses remain separate on the sign axis. The ordered
        ``scan`` and ``reflection`` dimensions lead the result. Unreachable
        Bragg poses are masked. A requested ``normalize_at_eV`` must match one
        scan slot exactly. Unsupported or dark references give NaN.

        Use ``friedel_weight=None`` for the original signed rows, including
        repeated indices. This also avoids computing the opposite pose.

        The plane direction points towards the outgoing arm at low 2θ.
        roll_zero_uvw is projected into the pole-normal plane and aligned to s.
        Optional azimuths rotate grains about each signed pole in degrees.
        Nonnegative roll masses are normalized before averaging intensities.
        The harmonic method uses nine node evaluations for larger E1 grids.
        Auto uses the nine-node identity for profitable supported CUDA rolls.
        The explicit path handles short, ineligible or cancellation-sensitive rolls.
        ``analyzer_basis`` selects the scattering plane, the sample surface
        or a real laboratory first-axis reference.
        """
        return cls(
            "track_bragg", solver, hkl=hkl, roll_zero_uvw=roll_zero_uvw,
            f0_mode=f0_mode, plane_direction=plane_direction,
            analyzer_weights=analyzer_weights, normalize_at_eV=normalize_at_eV, apply_displacements=apply_displacements,
            roll_angles_deg=roll_angles_deg, roll_weights=roll_weights, roll_method=roll_method, domain=domain,
            analyzer_basis=analyzer_basis, friedel_weight=friedel_weight,
        )

    @classmethod
    def fixed_panel(
        cls, panel, *, roi=None, specimen_rotation=None, analyzer_weights=None, normalize_at_eV=None,
        f0_mode="finite_q", apply_displacements=True, domain=None, analyzer_basis=None, lines=None, aperture=None,
    ):
        """Evaluate finite-object Born intensity on fixed physical pixels.

        ``specimen_rotation`` maps the specimen to the lab. Texture rotations
        map the crystal to the specimen. The same laboratory beam illuminates
        every grain and the accepted pixels remain fixed across energies.
        ``analyzer_basis`` selects the outgoing basis for ``I_analyzed``.
        """
        return cls(
            "fixed_panel", panel=panel, roi=roi, specimen_rotation=specimen_rotation,
            analyzer_weights=analyzer_weights, normalize_at_eV=normalize_at_eV,
            f0_mode=f0_mode, apply_displacements=apply_displacements, domain=domain, analyzer_basis=analyzer_basis,
            lines=lines, aperture=aperture,
        )

    @classmethod
    def powder(cls, radial_edges_Ainv, azimuth_edges_rad, *, azimuth_zero, radial_order=None, azimuth_order=None,
               specimen_rotation=None, analyzer_weights=None, analyzer_basis=None, domain=None,
               f0_mode="finite_q", apply_displacements=True, lines=None, aperture=None):
        """Integrate finite-object Born power in beam-centered polar detector bins.

        Supply an explicit Texture to Diffraction for the grain population.
        The two quadrature orders apply within each bin in q²/(2k²) and
        azimuth respectively. With isolated lines, giving both orders selects
        unchecked fixed quadrature. By default the line support is resolved.
        The integral uses outgoing solid angle, and finite domains are per
        coherent domain. Azimuth is right-handed about the beam from the
        transverse projection of azimuth_zero.
        """
        fixed = radial_order is not None and azimuth_order is not None
        grid = PowderGrid.bins(radial_edges_Ainv, azimuth_edges_rad, azimuth_zero,
                              6 if radial_order is None else radial_order, 8 if azimuth_order is None else azimuth_order,
                              fixed_quadrature=fixed)
        return cls("powder", powder_grid=grid, specimen_rotation=specimen_rotation,
                   analyzer_weights=analyzer_weights, analyzer_basis=analyzer_basis,
                   domain=domain, f0_mode=f0_mode, apply_displacements=apply_displacements, lines=lines,
                   aperture=aperture)

    @classmethod
    def powder_rays(cls, k_out, *, specimen_rotation=None, analyzer_weights=None, analyzer_basis=None,
                    domain=None, f0_mode="finite_q", apply_displacements=True, lines=None):
        """Evaluate differential powder power at explicit outgoing unit rays without angular integration."""
        grid = PowderGrid.directions(k_out)
        return cls("powder", powder_grid=grid, specimen_rotation=specimen_rotation,
                   analyzer_weights=analyzer_weights, analyzer_basis=analyzer_basis,
                   domain=domain, f0_mode=f0_mode, apply_displacements=apply_displacements, lines=lines)
