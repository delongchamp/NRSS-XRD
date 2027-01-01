"""Vacuum and straight-path coherent scattering for the layered scan."""

import numpy as np

from .conventions import wavelength_A
from .ensemble import probabilities
from .polarization import outgoing_analyzers
from .tracking import project_fields


def straight_attenuation(stack, energy):
    """Read isotropic linear intensity attenuation in inverse angstroms."""
    epsilon = np.stack([layer.permittivity(energy) for layer in stack.layers])
    if epsilon[0, 0] != 1 or np.any(epsilon[:, 0] != epsilon[:, 1]):
        raise ValueError("straight-path attenuation requires vacuum ambient and isotropic layers")
    return 4*np.pi/wavelength_A(energy) * np.sqrt(epsilon[:, 0]).imag


def grazing_born_power(backend, stack, energy, beam, rays, groups, weights, analyzer_basis, attenuation):
    """Sum site amplitudes at their physical depths before projecting channel powers."""
    xp = backend.xp
    probability, _ = probabilities(weights, len(groups))
    transfer = 2*np.pi/wavelength_A(energy) * (rays - beam.k_in)
    q = xp.asarray(transfer)
    q_length = np.linalg.norm(transfer, axis=1)
    incoming = beam.fields([0.])
    fields = None if incoming is None else xp.asarray(incoming)
    density = None if incoming is not None else xp.asarray(beam.coherencies)
    analyzer, _ = outgoing_analyzers(beam.k_in, rays, analyzer_basis, default="surface")
    analyzer = xp.asarray(analyzer)
    above = np.zeros(len(stack.layers))
    if attenuation is not None:
        above[2:] = np.cumsum(np.diff(stack.interface_depth_A) * attenuation[1:-1])
        path = xp.asarray(0.5*(1/-beam.k_in[2] + 1/rays[:, 2]))
    layer_ids = {layer.name: i for i, layer in enumerate(stack.layers)}
    sites_per_block = max(1, min(8192, (16*2**20)//max(1, 48*len(rays))))
    power = 0.
    from .layered_scattering import _attenuated_repeat, _coherent_regions, _uniform_phase

    for group, mass in zip(groups, probability, strict=True):
        if mass <= 0:
            continue
        amplitude = xp.zeros((len(rays), 3, 3), dtype=xp.complex128)
        for region in _coherent_regions(group):
            layer = layer_ids[region.layer]
            start = stack.interface_depth_A[layer-1] if layer else 0.
            for term, coefficient in region._response_terms(q_length):
                multiplier = 1 if coefficient is None else xp.asarray(coefficient)[:, None]
                if term.uniform_cell is not None:
                    _, near, _, vectors, counts, center, edges, offsets = term._cell_geometry(stack)
                    slope = q[:, 2]
                    common_loss = 0.
                    if attenuation is not None:
                        slope = slope + 1j*(path*attenuation[layer])
                        common_loss = path*(above[layer]+max(0., near-start)*attenuation[layer])
                    lateral = q[:, :2]
                    delta = common_loss
                    copies = 1.
                    for axis, count in enumerate(counts):
                        if count == 1:
                            continue
                        step = vectors[:, axis]
                        z = -1j*(lateral @ xp.asarray(step[:2]) + slope*step[2])
                        flip = z.real > 0
                        delta = delta - xp.where(flip, (count-1)*z, 0.)
                        copies *= _attenuated_repeat(xp, xp.where(flip, -z, z), count)
                    common = (1j*(slope*(-center[2]-near) + q[:, 2]*near - lateral @ xp.asarray(center[:2]))
                              - delta)
                    edge_xy = lateral @ xp.asarray(edges[:2])
                    source = xp.asarray((term._contrast*term._occupancy[:, None, None]).reshape(-1, 9))
                    for first in range(0, len(offsets), sites_per_block):
                        part = slice(first, first+sites_per_block)
                        xyz = xp.asarray(offsets[part])
                        phase = _uniform_phase(xp, slope, common, edge_xy, -xp.asarray(edges[2]),
                                               lateral @ xyz[:, :2].T, -xyz[:, 2])
                        values = xp.asarray(copies).reshape(-1, 1) * (phase @ source[part])
                        amplitude += (values * multiplier).reshape(amplitude.shape)
                    continue
                for positions, contrast, occupancy in term._blocks(sites_per_block):
                    center = positions[0]
                    local = xp.asarray(positions - center)
                    exponent = -1j * (q @ local.T)
                    if attenuation is not None:
                        depth = np.maximum(0., -positions[:, 2] - start)
                        optical_depth = xp.asarray(above[layer] + depth*attenuation[layer])
                        exponent -= path[:, None] * optical_depth
                    source = (contrast * occupancy[:, None, None]).reshape(-1, 9)
                    values = (xp.exp(-1j*(q @ xp.asarray(center)))[:, None]
                              * (xp.exp(exponent) @ xp.asarray(source)))
                    amplitude += (values * multiplier).reshape(amplitude.shape)
        _, analyzed = project_fields(xp, amplitude, analyzer, fields, density)
        power = power + mass*analyzed
    return power
