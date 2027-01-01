"""Small input and calculation routines for the materials tutorials."""

from hashlib import sha256
from importlib.resources import files
import json

import numpy as np
import xarray as xr

from .conventions import rotation, wavelength_A
from .diffraction import Diffraction, Material, SiteMap
from .experiments import Beam, Experiment
from .optics import OpticalConstants


def example_bytes(name):
    """Read a self-contained example and validate it against the resource manifest."""
    root = files("NRSS_XRD").joinpath("data/workflow_examples")
    manifest = json.loads(root.joinpath("manifest.json").read_bytes())
    if name not in manifest:
        raise ValueError(f"unknown workflow example {name!r}")
    payload = root.joinpath(name).read_bytes()
    if sha256(payload).hexdigest() != manifest[name]:
        raise ValueError(f"workflow example {name!r} failed its SHA256 check")
    return payload


def optical_table(source, *, basis, kind, energy_unit="eV", factor_unit="electron"):
    """Read energy_eV followed by paired <axis>_f1,<axis>_f2 columns.

    Specify one axis for a scalar response, three named axes for a diagonal
    tensor. The input f2 column is absorptive and nonnegative.
    """
    if energy_unit != "eV" or factor_unit != "electron":
        raise ValueError("optical table units must be eV and electron")
    basis = tuple(basis)
    if len(basis) not in (1, 3) or len(set(basis)) != len(basis):
        raise ValueError("declare one or three distinct optical basis names")
    if kind not in ("forward_total", "anomalous_correction"):
        raise ValueError("declare forward_total or anomalous_correction factors")
    table = np.genfromtxt(source, delimiter=",", names=True, encoding="utf-8", ndmin=1)
    columns = tuple(f"{axis}_{component}" for axis in basis for component in ("f1", "f2"))
    if table.dtype.names != ("energy_eV", *columns):
        raise ValueError(f"optical table columns must be energy_eV followed by {columns}")
    values = np.column_stack([table[name] for name in columns])
    return response(table["energy_eV"], values[:, ::2], values[:, 1::2], kind=kind)


def response(energy, f1, f2, *, kind="forward_total"):
    if not np.all(np.asarray(f2) >= 0):
        raise ValueError("tabulate absorptive f2 >= 0 for the convention f1 - i f2")
    if np.ndim(f1) == 2:
        if f1.shape[1] == 1:
            f1, f2 = f1[:, 0], f2[:, 0]
        else:
            f1, f2 = (a[:, :, None] * np.eye(3) for a in (f1, f2))
    return OpticalConstants.from_table(energy, f1, f2, kind=kind)


def site_model(crystal, optics, *, tilt_deg=0, ring_sites=()):
    """Bind named elemental donors and rotate only the designated parent sites."""
    present = set(crystal.elements)
    if present - optics.keys():
        raise ValueError(f"unmapped elements {sorted(present - optics.keys())}")
    parents = getattr(crystal.provenance, "expansion", ())
    parent_ids = {record.site_id: record.parent_id for record in parents}
    if set(ring_sites) - set(parent_ids.values()):
        raise ValueError("an optical frame refers to an unknown CIF parent site")
    frames = {site: rotation((0, 0, 1), tilt_deg) for site, parent in parent_ids.items() if parent in ring_sites}
    materials = {i: Material(i, species, optics[species]) for i, species in enumerate(sorted(present), 1)}
    indices = {material.name: i for i, material in materials.items()}
    sites = SiteMap(dict(zip(crystal.site_ids, (indices[e] for e in crystal.elements))), frames=frames)
    return materials, sites


def structure_factors(crystal, optics, energies, hkl, *, tilt_deg=0, ring_sites=()):
    materials, sites = site_model(crystal, optics, tilt_deg=tilt_deg, ring_sites=ring_sites)
    query = Experiment.structure_factors(hkl, f0_mode="as_tabulated", apply_displacements=False)
    return Diffraction(crystal, materials, sites, {"Energies": energies}, experiment=query,
                       backend="numpy").run().F_crystal


def species_phases(crystal, hkl):
    """Direct position-space sum at each signed reciprocal vector."""
    q = 2 * np.pi * np.atleast_2d(hkl) @ np.linalg.inv(crystal.cell_A)
    phase = np.exp(-1j * (q @ crystal.positions_A.T)) * crystal.occupancy
    elements = np.asarray(crystal.elements)
    return {e: phase[:, elements == e].sum(axis=1) for e in sorted(set(elements))}


def ion_weight(h, x_A, d_A, model, *, loading=.8, width_A=1.35):
    q = 2 * np.pi * np.asarray(h) / d_A
    if model == "single":
        return loading * np.exp(-1j * q * x_A)
    if model in ("pair", "gaussian"):
        weight = loading * np.cos(q * x_A)
        return weight if model == "pair" else weight * np.exp(-.5 * (q * width_A)**2)
    raise ValueError(f"unknown ion distribution {model!r}")


def depth_average(mu_Ainv, thickness_A, incident_sine, exit_sine):
    """Straight-path power averaged over independent uniform source depths."""
    u = np.asarray(mu_Ainv) * thickness_A * (1 / incident_sine + 1 / exit_sine)
    return np.divide(-np.expm1(-u), u, out=np.ones_like(u), where=u != 0)


def chloride_scan(crystal, energy, host, ion, *, loading=.8, thickness_A=1000., u_A2=.08,
                  ring_sites=("S1", "C1", "C2", "C3", "C4")):
    """Calculate scalar site factors in a vertical tracked-Bragg plane."""
    hkl = np.array([[1, 0, 0], [2, 0, 0]])
    d_A = 1 / np.linalg.norm(np.linalg.inv(crystal.cell_A)[0])
    offsets = np.array([3.12, d_A / 4, 6., d_A / 2])
    beam = Beam.grazing(1.6, "s")
    experiment = Experiment.track_bragg(hkl, roll_zero_uvw=[0, 0, 1], plane_direction=[0, 0, 1],
                                        f0_mode="as_tabulated", apply_displacements=False)
    parent = {record.site_id: record.parent_id for record in crystal.provenance.expansion}
    ring = np.array([parent[site] in ring_sites for site in crystal.site_ids])
    if ring.sum() != 20:
        raise ValueError("20 ring sites are required for the four-repeat chloride example")

    q = 2 * np.pi * hkl[:, 0] / d_A
    wavelength = wavelength_A(energy)
    exit_angle = 2 * np.arcsin(wavelength[:, None] * q / (4 * np.pi)) - np.deg2rad(1.6)
    mu = 2 * 2.8179403262e-5 * wavelength / np.linalg.det(crystal.cell_A)
    forward = sum(crystal.elements.count(e) * host(e, 0.) for e in set(crystal.elements))
    loss = mu[:, None] * -(forward + loading * ion(0.)).imag[:, None]
    attenuation = depth_average(loss, thickness_A, -beam.k_in[2], np.sin(exit_angle))

    models = ("single", "pair", "gaussian")
    powers = np.empty((3, 4, 2, len(energy), 2))
    weights = np.empty((3, 4, 2), complex)
    for order, magnitude in enumerate(q):
        h = order + 1
        host_values = {e: host(e, magnitude) * np.exp(-.5 * u_A2 * magnitude**2)
                       for e in set(crystal.elements)}
        phases = np.exp(-2j * np.pi * h * crystal.fractional[:, 0]) * crystal.occupancy
        values = np.stack([host_values[e] for e in crystal.elements], axis=1)
        values[:, ring] -= loading / ring.sum() * np.exp(-.5 * u_A2 * magnitude**2)
        host_f = np.stack((values @ phases, values @ phases.conj()), axis=1)
        for i, model in enumerate(models):
            for j, x in enumerate(offsets):
                weight = ion_weight(h, x, d_A, model, loading=loading)
                weights[i, j, order] = weight
                ion_f = (-1)**h * np.array([weight, weight.conjugate()]) * ion(magnitude)[:, None]
                powers[i, j, order] = abs(host_f + ion_f)**2 * attenuation[:, order, None]

        # Check the real host and the signed phase/geometry independently through the public API.
        optics = {e: OpticalConstants(energy, f, kind="forward_total") for e, f in host_values.items()}
        registry, sites = site_model(crystal, optics)
        observed = Diffraction(crystal, registry, sites, {"Energies": energy}, beam=beam,
                               experiment=experiment, backend="numpy").run()
        bare = np.stack((np.stack([host_values[e] for e in crystal.elements], 1) @ phases,
                         np.stack([host_values[e] for e in crystal.elements], 1) @ phases.conj()), axis=1)
        np.testing.assert_allclose(observed.I_signed.isel(reflection=order).values[..., 0], abs(bare)**2,
                                   rtol=1e-9, atol=1e-8)

    return xr.Dataset(
        {"power": (("model", "offset", "h", "scan", "sign"), powers),
         "ion_weight": (("model", "offset", "h"), weights)},
        coords={"model": list(models), "offset": ["near", "quarter", "six", "half"],
                "x_A": ("offset", offsets), "h": [1, 2], "scan": np.arange(len(energy)),
                "energy_eV": ("scan", energy), "sign": ["+", "−"]},
        attrs={"power_units": "e²", "length_units": "Å"},
    )


def signed_power(phases, factors):
    """Average the two finite powers for species coefficients at positive q."""
    return .5 * (abs(phases @ factors.T)**2 + abs(phases.conj() @ factors.T)**2)
