"""Plane-stratified reciprocal optical modes with stable interface anchors."""

from dataclasses import dataclass

import numpy as np

from .backends import resolve_backend
from .conventions import frozen, real_array, wavelength_A
from .optics import OpticalConstants


def _permittivity(values, quantity, *, tensor, name):
    if tensor:
        axial = values[..., 0, 0, None, None] * np.diag([1, 1, 0]) + values[..., 2, 2, None, None] * np.diag([0, 0, 1])
        if not np.allclose(values, axial, atol=1e-13, rtol=0):
            raise ValueError(f"layer {name!r} requires an isotropic or surface-normal uniaxial response")
        principal = values[..., [0, 2], [0, 2]]
    else:
        principal = np.stack([values, values], axis=-1)
    if quantity == "index_decrement":
        dielectric = (1 - principal.conj())**2
    elif quantity == "susceptibility":
        dielectric = principal + 1
    else:
        dielectric = principal
    if np.any(principal.imag < 0) or np.any(dielectric.imag < 0):
        raise ValueError(f"layer {name!r} must be a passive medium under exp(-i omega t)")
    if np.any(dielectric == 0) or not np.all(np.isfinite(dielectric)):
        raise ValueError(f"layer {name!r} requires finite nonzero principal permittivities")
    return dielectric


@dataclass(frozen=True, slots=True, eq=False, init=False)
class Layer:
    """One isotropic or surface-normal uniaxial medium.

    A layer takes independently supplied bulk OpticalConstants. A thickness
    in nm makes it a finite film. Omit thickness for a half-space. The
    default response is vacuum. Depth increases into the stack.
    """

    name: str
    optics: OpticalConstants
    thickness_nm: float | None

    def __init__(self, name, optics=None, *, thickness_nm=None):
        if not isinstance(name, str) or not name:
            raise ValueError("layer name must be a nonempty string")
        if optics is None:
            optics = OpticalConstants(None, 0j, scope="bulk", quantity="index_decrement")
        if not isinstance(optics, OpticalConstants) or optics.scope != "bulk":
            raise ValueError(f"layer {name!r} requires an independent bulk optical response")
        if thickness_nm is not None:
            thickness = real_array(thickness_nm, "thickness_nm")
            if thickness.ndim != 0 or thickness < 0 or not np.isfinite(10 * thickness):
                raise ValueError("thickness_nm must be finite, nonnegative and representable in Å")
            thickness_nm = float(thickness)
        tensor = optics.factors.ndim == (2 if optics.energy_eV is None else 3)
        _permittivity(optics.factors, optics.quantity, tensor=tensor, name=name)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "optics", optics)
        object.__setattr__(self, "thickness_nm", thickness_nm)

    def permittivity(self, energy_eV):
        """Return dimensionless principal (in-plane, normal) permittivity."""
        try:
            values = self.optics.at(energy_eV)
        except ValueError as exc:
            raise ValueError(f"layer {self.name!r} optical coverage: {exc}") from exc
        return _permittivity(
            values, self.optics.quantity, tensor=values.ndim == np.ndim(energy_eV) + 2, name=self.name,
        )


@dataclass(frozen=True, slots=True, eq=False, init=False)
class LayerStack:
    """A lossless ambient, ordered finite films and a semi-infinite substrate.

    The first interface is at depth zero with external laboratory Z upward.
    Film starts and ends are expressed in Å. The bulk response sets the
    propagating background and is independent of an atomic motif response.
    """

    layers: tuple[Layer, ...]
    interface_depth_A: np.ndarray

    def __init__(self, ambient, films, substrate):
        films = tuple(films)
        layers = (ambient, *films, substrate)
        if not all(isinstance(layer, Layer) for layer in layers):
            raise TypeError("ambient, films and substrate must contain Layer objects")
        if any(layer.thickness_nm is None for layer in films) or ambient.thickness_nm is not None or substrate.thickness_nm is not None:
            raise ValueError("the ambient and substrate must be half-spaces and interior films must be finite")
        if len({layer.name for layer in layers}) != len(layers):
            raise ValueError("all layer names must be unique")
        depths = np.concatenate([[0.], np.cumsum([10 * layer.thickness_nm for layer in films])])
        if np.any(~np.isfinite(depths)):
            raise ValueError("interface depth must remain finite")
        object.__setattr__(self, "layers", layers)
        object.__setattr__(self, "interface_depth_A", frozen(depths))

    def solve(self, energy_eV, elevation_deg, polarization, *, backend="numpy", device=None):
        """Solve unit-electric-amplitude incidence for broadcast energies and elevations.

        Elevation uses degrees from the surface in (0, 90]. ``s`` is TE.
        ``p`` is TM using magnetic admittance and its signed electric basis.
        The returned fields and powers are native to the named backend.
        """
        if polarization not in ("s", "p"):
            raise ValueError("polarization must be 's' or 'p'")
        energy, elevation = np.broadcast_arrays(real_array(energy_eV, "energy_eV"), real_array(elevation_deg, "elevation_deg"))
        if not energy.size or np.any((elevation <= 0) | (elevation > 90)):
            raise ValueError("elevation_deg must be from the surface in (0, 90] degrees")
        wave_number = 2 * np.pi / wavelength_A(energy)
        epsilon = np.stack([layer.permittivity(energy) for layer in self.layers], axis=-2)
        ambient = epsilon[..., 0, :]
        if np.any(ambient.imag != 0) or np.any(ambient.real <= 0) or np.any(ambient[..., 0] != ambient[..., 1]):
            raise ValueError("ambient must be lossless, isotropic and have positive permittivity")
        medium = resolve_backend(backend, device)
        with medium.context():
            solution = _solve_modes(medium, self, wave_number, epsilon, elevation, polarization)
            medium.synchronize()
        return solution


@dataclass(frozen=True, slots=True, eq=False)
class LayerModes:
    """Native optical mode arrays with downward and upward amplitudes at their anchors."""

    stack: LayerStack
    polarization: str
    backend: object
    k0_Ainv: object
    depth_wave_number_Ainv: object
    down: object
    up: object
    tangential: object
    normal: object
    reflection: object
    transmission: object
    reflectivity: object
    transmissivity: object

    def field(self, layer, depth_A, *, azimuth_deg=0., return_paths=False):
        """Evaluate the lab electric vector at absolute depth in Å within a named layer.

        Azimuth gives the direction of the launched lateral wave in lab XY.
        Depth and azimuth broadcast against the energy and elevation shape.
        Set return_paths to retain the two signed propagation contributions.
        """
        names = tuple(medium.name for medium in self.stack.layers)
        if layer not in names:
            raise ValueError(f"unknown optical layer {layer!r}")
        index = names.index(layer)
        depth = real_array(depth_A, "depth_A")
        azimuth = np.deg2rad(real_array(azimuth_deg, "azimuth_deg"))
        if index == 0:
            if np.any(depth > 0):
                raise ValueError("ambient depth must be at or above the first interface")
            top = bottom = 0.
        else:
            top = self.stack.interface_depth_A[index - 1]
            bottom = self.stack.interface_depth_A[index] if index < len(names) - 1 else top
            if np.any(depth < top) or (index < len(names) - 1 and np.any(depth > bottom)):
                raise ValueError(f"depth_A lies outside layer {layer!r}")
        with self.backend.context():
            xp = self.backend.xp
            depth = xp.asarray(depth)
            azimuth = xp.asarray(azimuth)
            sine, cosine = xp.sin(azimuth), xp.cos(azimuth)
            x, y = cosine, sine
            height = self.depth_wave_number_Ainv[..., index]
            forward = self.down[..., index] * xp.exp(1j * height * (depth - top))
            if index == len(names) - 1:
                backward = xp.zeros_like(forward)
            else:
                backward = self.up[..., index] * xp.exp(1j * height * (bottom - depth))
            if self.polarization == "s":
                s = xp.stack([-y, x, xp.zeros_like(x)], axis=-1)
                forward_field, backward_field = forward[..., None] * s, backward[..., None] * s
            else:
                lateral = xp.stack([x, y, xp.zeros_like(x)], axis=-1)
                h = self.tangential[..., index, None] * lateral
                z = self.normal[..., index, None] * xp.asarray([0., 0., 1.])
                forward_field = forward[..., None] * (h + z)
                backward_field = backward[..., None] * (-h + z)
            if return_paths:
                return xp.stack([forward_field, backward_field], axis=-2)
            return forward_field + backward_field


def _solve_modes(backend, stack, k0, epsilon, elevation, polarization):
    """Compose passive round trips from the substrate toward the ambient."""
    xp = backend.xp
    k0 = xp.asarray(k0)
    epsilon = xp.asarray(epsilon)
    eps_t, eps_z = epsilon[..., 0], epsilon[..., 1]
    reference = eps_t[..., :1].real
    sine = xp.sin(xp.deg2rad(xp.asarray(elevation)))[..., None]
    parallel = xp.sqrt(reference) * xp.cos(xp.deg2rad(xp.asarray(elevation)))[..., None]
    distance = xp.asarray([0., *(10 * layer.thickness_nm for layer in stack.layers[1:-1]), 0.])
    if polarization == "s":
        normal_square = eps_t - reference + reference * sine**2
    else:
        normal_square = (eps_z - reference + reference * sine**2) * eps_t / eps_z
    normal_mode = xp.sqrt(normal_square)
    wrong = (normal_mode.imag < 0) | ((normal_mode.imag == 0) & (normal_mode.real < 0))
    normal_mode = xp.where(wrong, -normal_mode, normal_mode)
    # At a degenerate internal critical point evaluate the continuous small-w limit.
    normal_mode = xp.where(normal_mode == 0, 1e-8 + 1e-8j, normal_mode)
    admittance = normal_mode if polarization == "s" else normal_mode / eps_t
    wave_depth = k0[..., None] * normal_mode
    travel = xp.exp(1j * wave_depth * distance)
    sum_y = admittance[..., :-1] + admittance[..., 1:]
    reflection = (admittance[..., :-1] - admittance[..., 1:]) / sum_y
    total = xp.zeros_like(normal_mode)
    denominator = xp.ones_like(reflection)
    for interface in range(len(stack.layers) - 2, -1, -1):
        below = total[..., interface + 1] * travel[..., interface + 1]**2
        denominator[..., interface] = 1 + reflection[..., interface] * below
        total[..., interface] = (reflection[..., interface] + below) / denominator[..., interface]
    down = xp.zeros_like(normal_mode)
    down[..., 0] = 1 if polarization == "s" else xp.sqrt(reference[..., 0])
    for interface in range(len(stack.layers) - 1):
        through = 2 * admittance[..., interface] / (sum_y[..., interface] * denominator[..., interface])
        down[..., interface + 1] = down[..., interface] * travel[..., interface] * through
    up = total * down * travel
    transmission = down[..., -1] / down[..., 0]
    reflectivity = abs(total[..., 0])**2
    transmissivity = (admittance[..., -1].real / admittance[..., 0].real) * abs(transmission)**2
    return LayerModes(
        stack, polarization, backend, k0, wave_depth, down, up, admittance, parallel / eps_z,
        total[..., 0], transmission, reflectivity, transmissivity,
    )
