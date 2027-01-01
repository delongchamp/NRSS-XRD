"""Explicit whole-group image choices for deterministic finite crystallites."""

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from .crystal import Crystal, _DerivedProvenance
from .sp2_dispatch import array_identity, physical_layered, workflow_call


def termination_series_inputs(plans, populations, mixtures, fields, analyzer_basis):
    return dict(cases=[[physical_layered(plan, groups) for groups in row]
                       for plan, row in zip(plans, populations, strict=True)],
                mixtures=array_identity(mixtures), fields=array_identity(fields), analyzer=array_identity(analyzer_basis))


def layered_termination_series(plans, populations, mixtures, *, fields, analyzer_basis=None,
                               method="auto", recipe_registry=None, audit_signed=False):
    """Return ordered energy, pose and finite-cut powers plus population mixtures."""
    from .layered_scattering import _coherent_regions

    plans = tuple(plans)
    populations = tuple(tuple(tuple(_coherent_regions(group) for group in groups) for groups in row)
                        for row in populations)
    if not plans or len(plans) != len(populations) or not populations[0]:
        raise ValueError("provide finite-cut poses in energy order")
    medium = plans[0].backend
    if any((plan.backend.name, plan.backend.device) != (medium.name, medium.device)
           or not np.array_equal(plan.k_out, plans[0].k_out) for plan in plans):
        raise ValueError("all energies need the same backend, device and ordered rays")
    if any(len(row) != len(populations[0]) for row in populations):
        raise ValueError("each energy needs the same ordered pose count")
    workspace = min(plan.trial_workspace_bytes for plan in plans)
    physical = lambda: termination_series_inputs(plans, populations, mixtures, fields, analyzer_basis)

    def execute(route):
        xp = medium.xp
        with medium.context():
            rows = [[plan.termination_mixture(groups, mixtures, fields=fields, analyzer_basis=analyzer_basis,
                                               method=route, audit_signed=audit_signed) for groups in row]
                    for plan, row in zip(plans, populations, strict=True)]
            components = xp.stack([xp.stack([part[0] for part in row]) for row in rows])
            mixed = xp.stack([xp.stack([part[1] for part in row], axis=1) for row in rows], axis=1)
            medium.synchronize()
            details = dict(executed=route, imaginary_peak=0.)
            if audit_signed:
                for key in ("J_sp_mean", "signed_paths"):
                    packed = xp.stack([xp.stack([part[2][key] for part in row]) for row in rows])
                    details[key] = medium.to_host(packed)
            return medium.to_host(components), medium.to_host(mixed), details

    return workflow_call("CMIX", medium, workspace, physical, method, recipe_registry, execute)


@dataclass(frozen=True, slots=True, init=False)
class ConnectedTermination:
    """A named selection of periodic images for supplied chemical groups.

    Site IDs must appear in exactly one group. Image shifts are signed
    integer lattice translations keyed by group, with an explicit zero
    permitted. Applying a choice preserves site order and assignments.
    """

    name: str
    groups: tuple[tuple[str, tuple[str, ...], tuple[int, int, int]], ...]

    def __init__(self, name, groups, image_shifts):
        if not isinstance(name, str) or not name or not isinstance(groups, Mapping) or not groups:
            raise ValueError("provide a nonempty name and labeled groups")
        if not isinstance(image_shifts, Mapping) or groups.keys() != image_shifts.keys():
            raise ValueError("give one explicit image shift for every group")
        seen, rows = set(), []
        for label, sites in groups.items():
            if not isinstance(label, str) or not label or isinstance(sites, str):
                raise ValueError("each group needs a label and a sequence of site IDs")
            ordered = tuple(sites)
            if (not ordered or any(not isinstance(site, str) or not site for site in ordered)
                    or len(set(ordered)) != len(ordered) or seen.intersection(ordered)):
                raise ValueError("group sites must have unique nonempty IDs")
            shift = tuple(image_shifts[label])
            if len(shift) != 3 or any(isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral)
                                      or abs(n) >= 2**52 for n in shift):
                raise ValueError("group image shifts must be three representable signed integers")
            seen.update(ordered)
            rows.append((label, ordered, tuple(map(int, shift))))
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "groups", tuple(rows))

    def apply(self, crystal):
        """Move entire groups while preserving factors, occupancy and cell."""
        if not isinstance(crystal, Crystal) or crystal.fractional is None:
            raise ValueError("a connected termination requires a periodic crystal")
        by_site = {site: shift for _, group, shift in self.groups for site in group}
        if set(by_site) != set(crystal.site_ids):
            raise ValueError("the declared groups must cover the crystal site IDs exactly")
        shifts = np.asarray([by_site[site] for site in crystal.site_ids], dtype=float)
        positions = crystal.fractional+shifts
        if not np.allclose(positions-shifts, crystal.fractional, rtol=0., atol=16*np.finfo(float).eps):
            raise ValueError("group image shifts would lose fractional position precision")
        provenance = crystal.provenance
        if isinstance(provenance, _DerivedProvenance):
            provenance = _DerivedProvenance(provenance.source, (*provenance.transformations, self))
        else:
            provenance = _DerivedProvenance(provenance, (self,))
        return Crystal(positions, site_ids=crystal.site_ids, elements=crystal.elements, occupancy=crystal.occupancy,
                       displacement_A2=crystal.displacement_A2, cell=crystal.cell_A, fractional=True,
                       provenance=provenance)
