"""Signed finite-domain line strengths and outgoing-ray power densities."""

from dataclasses import dataclass

import numpy as np

from .conventions import frozen, real_array, wavelength_A
from .domains import PeakProfile, _tail, profile_density
from .reflections import ReflectionTable, select_reflections
from .tracking import project_fields


@dataclass(frozen=True, slots=True, eq=False)
class IsolatedLines:
    """Intensity-only reciprocal lines for an independent domain population.

    The integrated scalar line strength is ``N * Vrecip * |F(G)|²``, where N
    is the number of cells in one domain or the total number of independent
    cells in the specimen. Vrecip is the reciprocal unit-cell volume.
    The 3D reciprocal profile converts that strength to differential power
    on the elastic Ewald surface. The radius truncates the profile without
    renormalization and conservatively determines the required signed orders.

    By default the panel integral resolves the clipped support for each
    signed order to a relative tolerance of 1e-7. Supply an explicit
    panel_quadrature_order with panel_rtol=None for unchecked fixed quadrature.
    """

    profile: PeakProfile
    support_Ainv: float
    cells_per_domain: int = 1
    total_cells: int | None = None
    hkl: np.ndarray | None = None
    panel_quadrature_order: int | None = None
    panel_rtol: float | None = None
    panel_max_order: int = 33

    def __post_init__(self):
        if not isinstance(self.profile, PeakProfile):
            raise TypeError("profile must be a PeakProfile")
        radius = real_array(self.support_Ainv, "support_Ainv")
        if radius.ndim or radius <= 0:
            raise ValueError("support_Ainv must be positive")
        object.__setattr__(self, "support_Ainv", float(radius))
        if self.panel_quadrature_order is None:
            object.__setattr__(self, "panel_quadrature_order", 6)
            if self.panel_rtol is None:
                object.__setattr__(self, "panel_rtol", 1e-7)
        for name in ("cells_per_domain", "total_cells", "panel_quadrature_order", "panel_max_order"):
            number = getattr(self, name)
            if number is None and name == "total_cells":
                continue
            if isinstance(number, (bool, np.bool_)) or not isinstance(number, (int, np.integer)) or number < 1:
                raise ValueError(f"{name} must be a positive integer")
            object.__setattr__(self, name, int(number))
        if self.panel_rtol is not None:
            tolerance = real_array(self.panel_rtol, "panel_rtol")
            if tolerance.ndim or tolerance <= 0 or self.panel_max_order <= self.panel_quadrature_order:
                raise ValueError("a panel tolerance requires a positive scalar and a larger panel_max_order")
            object.__setattr__(self, "panel_rtol", float(tolerance))
        if self.total_cells is not None and self.total_cells % self.cells_per_domain:
            raise ValueError("total_cells must contain a whole number of domains")
        if self.hkl is not None:
            from .experiments import signed_indices

            hkl = signed_indices(self.hkl)
            if np.any(~hkl.any(axis=1)) or len(np.unique(hkl, axis=0)) != len(hkl):
                raise ValueError("hkl must list unique nonzero signed reflections")
            object.__setattr__(self, "hkl", hkl)

    @property
    def omitted_volume_mass_bound(self):
        """Upper bound on discarded reciprocal volume probability per line."""
        limit = self.support_Ainv / (np.sqrt(3) * self.profile.fwhm_Ainv)
        fraction = self.profile.lorentzian_fraction
        gaussian = min(1., 2 * _tail(limit * np.sqrt(8*np.log(2)), False).sum())
        cauchy = min(1., 2 * _tail(2 * limit, True).sum())
        return (1 - fraction) * gaussian + fraction * cauchy


def prepare_lines(crystal, experiment, q, energies):
    lines = experiment.lines
    if experiment.observable == "powder" and experiment.powder_grid.radial is not None:
        lo, hi = experiment.powder_grid.radial[[0, -1]]
    elif experiment.observable == "fixed_panel":
        # The enclosing radial range also admits lines that only intersect
        # the interior or clipped edges of a detector pixel.
        lo, hi = 0., None
    else:
        radial = np.linalg.norm(q, axis=-1)
        lo, hi = radial.min(), radial.max()
    table = select_reflections(crystal, energies, q_min_Ainv=lo, q_max_Ainv=hi, support_Ainv=lines.support_Ainv)
    if lines.hkl is None:
        return table
    requested = {tuple(hkl) for hkl in lines.hkl}
    keep = np.array([tuple(hkl) in requested for hkl in table.hkl], dtype=bool)
    return ReflectionTable(
        *(frozen(values[keep]) for values in (table.hkl, table.q_xyz, table.d_A, table.multiplicity, table.scalar_absent)),
        frozen(table.supported[:, keep]), frozen(table.center_accessible[:, keep]),
    )


def signed_line_power(plan, q, scan, outgoing, fields, density, sample, rotations, available):
    """Combine explicit signed grain populations in power on one ordered scan slot."""
    from .panel_solve import _panel_scatter

    xp = plan.backend.xp
    lines = plan.experiment.lines
    table = plan.reflections
    n_incident = len(density) if fields is None else len(fields)
    powers = xp.zeros((len(table.hkl), len(q), 2, n_incident), dtype=q.dtype)
    ids = np.flatnonzero(table.supported[scan])
    if not len(ids):
        return powers
    reciprocal_volume = (2*np.pi)**3 / abs(np.linalg.det(plan.crystal.cell_A))
    normalization = reciprocal_volume * (lines.cells_per_domain if lines.total_cells is None else lines.total_cells)
    g = xp.asarray(table.q_xyz[ids], dtype=q.dtype)
    profile_axes = xp.asarray(lines.profile.rotation, dtype=q.dtype)
    widths = xp.asarray(lines.profile.fwhm_Ainv, dtype=q.dtype)
    for pose in available:
        rotation = rotations[pose]
        lab_g = g @ rotation.T
        lab = _panel_scatter(plan, lab_g, scan, rotation, sample)
        crystal_q = q @ rotation
        for index, row in enumerate(ids):
            delta = crystal_q - g[index]
            envelope = profile_density(xp, delta @ profile_axes, widths, lines.profile.lorentzian_fraction)
            envelope = xp.where(xp.sum(delta * delta, axis=-1) <= lines.support_Ainv**2, envelope, 0.)
            _, analyzed = project_fields(xp, xp.broadcast_to(lab[index], (len(q), 3, 3)), outgoing, fields, density)
            powers[row] += (plan.texture.weights[pose] * normalization * envelope)[:, None, None] * analyzed
    return powers


def line_coordinates(plan):
    """Label signed orders and distinguish radial accessibility from pose closure."""
    table = plan.reflections
    g_lab = np.einsum("pij,hj->phi", plan.experiment.specimen_rotation @ plan.texture.rotations, table.q_xyz)
    k = 2*np.pi / wavelength_A(plan.energies)
    residual = k[:, None, None] * (
        np.linalg.norm(plan.beam.k_in + g_lab[None, ...] / k[:, None, None, None], axis=-1) - 1
    )
    return {
        "reflection": np.arange(len(table.hkl)),
        "grain": np.arange(len(plan.texture.rotations)),
        "miller_axis": ["h", "k", "l"],
        "hkl": (("reflection", "miller_axis"), table.hkl),
        "line_G_xyz": (("reflection", "xyz"), table.q_xyz, {"units": "A^-1", "frame": "crystal"}),
        "line_multiplicity": ("reflection", table.multiplicity),
        "line_scalar_absent": ("reflection", table.scalar_absent),
        "line_radial_supported": (("scan", "reflection"), table.supported),
        "line_radial_center_accessible": (("scan", "reflection"), table.center_accessible),
        "line_pose_ewald_residual": (("scan", "grain", "reflection"), residual, {"units": "A^-1"}),
        "line_grain_weight": ("grain", plan.texture.weights),
        "line_grain_valid": ("grain", plan.texture.valid),
    }


def line_metadata(plan):
    lines = plan.experiment.lines
    return {
        "profile": "normalized reciprocal-volume mixture",
        "fwhm_Ainv": lines.profile.fwhm_Ainv.tolist(), "profile_rotation": lines.profile.rotation.tolist(),
        "lorentzian_fraction": lines.profile.lorentzian_fraction, "support_Ainv": lines.support_Ainv,
        "omitted_reciprocal_volume_mass_bound_per_line": lines.omitted_volume_mass_bound,
        "cells_per_domain": lines.cells_per_domain, "total_cells": lines.total_cells,
        "weight_law": "number of cells times reciprocal unit-cell volume times projected |F(G)|²",
        "aperture_measure": "outgoing solid angle",
        "population": "explicit weighted grains; sum signed contributions in power",
        "signed_subset": None if lines.hkl is None else lines.hkl.tolist(),
    }
