"""Prepared complex motif sampling for an azimuth distribution about lab Z."""

from dataclasses import dataclass

import numpy as np

from .azimuth_convergence import _average
from .conventions import frozen, real_array
from .domains import FiniteDomain
from .harmonics import _grid, _normalize_weights, _synthesize, path_pair_intensity
from .layered_scattering import LayeredScattering, ScatteringRegion, _array_identity, _attenuated_repeat
from .lattice_moments import LatticeMomentCache, _contract_short_grid, _short_grid_size, _short_moments
from .optics import atomic_f0
from .polarization import analyzer_reference, coherency_matrices, outgoing_analyzers, polarization_vectors
from .qualification import recipe_scope, stable_digest
from .cuda_memory import cuda_allocation_failure, working_space
from .qualified_recipes import read_workflow_recipe


@dataclass(frozen=True, slots=True)
class AzimuthResult:
    """Backend-native analyzer intensities, optional paths, and run provenance."""

    power: object
    paths: object
    diagnostics: dict


def _rotations(a):
    c, s = np.cos(a), np.sin(a)
    r = np.zeros((len(a), 3, 3))
    r[:, 0, 0] = r[:, 1, 1] = c
    r[:, 1, 0], r[:, 0, 1], r[:, 2, 2] = s, -s, 1
    return r


def _nodes(values, name):
    values = real_array(values, name)
    if values.ndim != 1 or not len(values) or np.any(np.diff(values) <= 0):
        raise ValueError(f"{name} must be a nonempty increasing vector")
    return frozen(values)


def _stencils(nodes, query, width, node_coordinate=None, query_coordinate=None):
    width = min(width, len(nodes))
    offsets = np.searchsorted(nodes, query) - width//2
    indices = np.clip(offsets, 0, len(nodes)-width)[:, None] + np.arange(width)
    lhs = nodes[indices] if node_coordinate is None else node_coordinate[indices]
    rhs = query if query_coordinate is None else query_coordinate
    numerator = rhs[:, None, None] - lhs[:, None, :]
    denominator = lhs[:, :, None] - lhs[:, None, :]
    diag = np.arange(width)
    numerator = np.broadcast_to(numerator, denominator.shape).copy()
    denominator[:, diag, diag] = numerator[:, diag, diag] = 1
    if np.any(denominator == 0):
        raise ArithmeticError("indistinguishable optical stencil nodes")
    return indices, np.prod(numerator/denominator, axis=-1)


class PreparedAzimuth:
    """A fixed beam, stack, detector, and motif with editable domain and weights.

    Optical samples are complex local path form factors on a Cartesian product
    of outgoing unit-vector components (k_y, k_z) in the forward hemisphere,
    and an odd periodic grid of spins about the laboratory surface normal.
    Exact detector fields, domain phases and elastic factors are applied at
    query points. A region's origin stays fixed while its motif and domain spin.

    The optional ``elastic_terms`` mapping gives an element and one real weight
    per motif site. Its isotropic correction is the weight times
    ``f0(|external q|) - f0(elastic_reference_Ainv)``, before site occupancy.
    Supply contrast at that reference, including any optical-mean subtraction.
    Creating a new instance after changing the stack, energy, motif, beam or
    optical nodes establishes a new table. Use release() to free this table.
    """

    def __init__(self, plan, region, *, optical_u=None, optical_v=None, optical_spins=49,
                 stencil=8, coordinates="direction", elastic_terms=None, elastic_reference_Ainv=None,
                 lattice_cache=None):
        if not isinstance(plan, LayeredScattering) or not isinstance(region, ScatteringRegion):
            raise TypeError("a layered plan and one coherent region are required")
        if (type(optical_spins) is not int or optical_spins < 3 or optical_spins % 2 != 1
                or type(stencil) is not int or stencil < 2):
            raise ValueError("use an odd optical spin count of at least three and stencil of at least two")
        if coordinates not in ("direction", "normal"):
            raise ValueError("coordinates must be direction or normal")
        if (optical_u is None) != (optical_v is None):
            raise ValueError("supply both optical direction axes or neither")
        if lattice_cache is not None and not isinstance(lattice_cache, LatticeMomentCache):
            raise TypeError("lattice_cache must be a LatticeMomentCache")
        self.lattice_cache = lattice_cache
        self.plan, self.region = plan, region
        self.backend = plan.backend
        self._names = tuple(layer.name for layer in plan.stack.layers)
        if region.layer not in self._names:
            raise ValueError(f"unknown optical layer {region.layer!r}")
        self._index = self._names.index(region.layer)
        self._local = region._offsets
        self._contrast = region._contrast
        self._spins, self._stencil, self._coordinates = optical_spins, stencil, coordinates
        self._u = None if optical_u is None else _nodes(optical_u, "optical_u")
        self._v = None if optical_v is None else _nodes(optical_v, "optical_v")
        if self._u is not None and (self._v[0] <= 0 or np.max(self._u**2)+self._v[-1]**2 >= 1):
            raise ValueError("optical directions must lie above the surface in the forward hemisphere")
        if region._elastic_terms:
            if elastic_terms is not None or elastic_reference_Ainv is not None:
                raise ValueError("specify elastic terms on the region or the azimuth plan once")
            elastic_terms = dict(region._elastic_terms)
            elastic_reference_Ainv = region._elastic_reference
        self._terms = tuple((key, frozen(real_array(value, "elastic term")))
                            for key, value in (elastic_terms or {}).items())
        if any(value.shape != (region.motif_size,) for _, value in self._terms):
            raise ValueError("each elastic term needs one weight per site")
        self._reference = elastic_reference_Ainv
        if self._terms:
            self._reference = float(real_array(elastic_reference_Ainv, "elastic_reference_Ainv"))
            if self._reference < 0:
                raise ValueError("elastic reference momentum must be nonnegative")
        self._reference_f0 = [atomic_f0(key, self._reference) for key, _ in self._terms]
        self._table = self._normal = None
        self._builds = self._uses = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()

    def release(self):
        """Drop the resident optical table, retaining the input configuration."""
        self._table = self._normal = None

    def with_response(self, contrast):
        """Prepare new local electron contrasts with the same stack and geometry.

        contrast uses the region's original local site order and coordinate
        system. The caller must conserve the propagation background or
        prepare a new stack. The returned instance has its own optical table
        and shares the explicitly supplied lattice cache.
        """
        region = ScatteringRegion(
            self.region.layer, self.region._offsets @ self.region.rotation, contrast,
            origin_A=self.region.origin_A, rotation=self.region.rotation, occupancy=self.region._occupancy,
            uniform_cell=self.region.uniform_cell,
        )
        # Preserve the original rounded placement and local coordinates.
        object.__setattr__(region, "_offsets", self.region._offsets)
        object.__setattr__(region, "_positions", self.region._positions)
        object.__setattr__(region, "domain", self.region.domain)
        return self.plan.prepare_azimuth(
            region, optical_u=self._u, optical_v=self._v, optical_spins=self._spins,
            stencil=self._stencil, coordinates=self._coordinates, elastic_terms=dict(self._terms),
            elastic_reference_Ainv=self._reference, lattice_cache=self.lattice_cache,
        )

    def _plan(self, rays, *, recipe="compact"):
        return self.plan._with_rays(rays, recipe=recipe)

    def _slopes(self, p):
        xp = self.backend.xp
        sign = xp.asarray([1., -1.])
        hin = xp.stack([m.depth_wave_number_Ainv[..., self._index] for m in p._modes_in])
        hout = xp.stack([m.depth_wave_number_Ainv[:, self._index] for m in p._modes_rev], axis=1)
        return hout, hout[..., None]*sign, hin[:, None]*sign

    def _domain_geometry(self, domain):
        if domain is None:
            return np.zeros(3), np.eye(3), (1, 1, 1)
        return (self.region.rotation @ domain.origin_A, self.region.rotation @ domain.repeat_vectors_A,
                tuple(map(int, domain.repeats)))

    def _check_depths(self, p, domain):
        origin, vectors, counts = self._domain_geometry(domain)
        ends = -vectors[2] * (np.array(counts, dtype=float)-1)
        near = -(self.region._positions[:, 2].max()+origin[2]) + np.minimum(0, ends).sum()
        far = -(self.region._positions[:, 2].min()+origin[2]) + np.maximum(0, ends).sum()
        # Validate the entire repeated domain with the public field bounds.
        p._incident_fields(self.region.layer, np.array([near, far]), paths=True)
        _, ho, hi = self._slopes(p)
        depth = -self.region.origin_A[2]
        exertion = max(abs(near-depth), abs(far-depth), np.max(abs(self._local[:, 2])))
        return ((float(abs(ho.imag).max()) + float(abs(hi.imag).max()))*exertion < 100
                and self._origin_valid(p, depth))

    def _origin_valid(self, p, depth):
        try:
            p._incident_fields(self.region.layer, np.array([depth]), paths=True)
        except ValueError:
            return False
        return True

    def _f0(self, p):
        if not self._terms:
            return None
        q = np.linalg.norm(p.q_lab_Ainv, axis=-1)
        return np.stack([atomic_f0(key, q)-reference
                         for (key, _), reference in zip(self._terms, self._reference_f0, strict=True)], axis=1)

    def _form(self, p, angles):
        xp = self.backend.xp
        depth = xp.asarray(-self._local[:, 2])
        _, ho, hi = self._slopes(p)
        xy = xp.asarray((_rotations(angles) @ self._local.T)[:, :2].transpose(1, 0, 2).copy()).reshape(2, -1)
        phase = xp.exp(-1j*(xp.asarray(p.q_lab_Ainv[:, :2]) @ xy)).reshape(len(p.valid),len(angles),-1)
        components = [self._contrast.reshape(-1, 9), *(w[:, None] for _, w in self._terms)]
        packed = xp.asarray(np.column_stack(components)*self.region._occupancy[:, None])
        packing = xp.exp(1j*hi[..., None]*depth)[..., None] * packed
        packing = packing.transpose(2, 0, 1, 3).reshape(len(depth), -1)
        out = xp.empty((*phase.shape[:2], 2, 2, 2, 2, packed.shape[-1]), dtype=xp.complex128)
        for b, u in ((0,0),(0,1),(1,0),(1,1)):
            rephase = xp.exp(1j*ho[:, b, u, None]*depth)
            values = (phase*rephase[:, None]) @ packing
            out[:, :, b, :, u] = values.reshape(*phase.shape[:2], 2, 2, packed.shape[-1])
        return out

    def _workspace(self):
        return working_space(self.backend, self.plan.trial_workspace_bytes)[0]

    def _form_bytes(self):
        return 64*(self.region.motif_size + 16*(9+len(self._terms)))

    def _tile(self, angles, recipe):
        resident = 0 if self._table is None else self._table.nbytes
        if recipe == "direct":
            per_ray = len(angles)*self._form_bytes()
        else:
            per_ray = (self._spins+4)*self._form_bytes()+4*16*16*len(angles)
        return max(1, (self._workspace()-resident)//per_ray)

    def _build(self):
        if self._table is not None:
            return
        if self._u is None:
            raise ValueError("sampled recipes require explicit optical direction nodes")
        angles = _grid(self._spins)
        u, v = np.meshgrid(self._u, self._v, indexing="ij")
        axes = np.column_stack((np.sqrt(1-u.ravel()**2-v.ravel()**2),u.ravel(),v.ravel()))
        width = 9+len(self._terms)
        need = len(axes)*self._spins*16*width*16
        available = self._workspace()-need
        per_ray = len(angles)*self._form_bytes()
        if available < per_ray:
            raise MemoryError("optical table exceeds the trial workspace")
        xp = self.backend.xp
        table = xp.empty((len(axes),self._spins,2,2,2,2,width), dtype=xp.complex128)
        tile = max(1,available//per_ray)
        for start in range(0,len(axes),tile):
            part = slice(start,start+tile)
            value = self._form(self._plan(axes[part]),angles)
            if not bool(xp.all(xp.isfinite(value))):
                raise ArithmeticError("nonfinite local optical form")
            table[part] = value
        self._normal = self.backend.to_host(self._slopes(self._plan(axes[:len(self._v)]))[0])
        self._table = table.reshape(len(self._u),len(self._v),*table.shape[1:])
        self._builds += 1

    def _interpolate(self, p):
        xp = self.backend.xp
        u, v = p.k_out[:, 1:].T
        ix, wx = _stencils(self._u,u,self._stencil)
        result = xp.zeros((len(u), *self._table.shape[2:]), dtype=xp.complex128)
        normal = self.backend.to_host(self._slopes(p)[0]) if self._coordinates == "normal" else None
        for b in range(2):
            iz, wz = _stencils(self._v, v, self._stencil,
                              None if normal is None else self._normal[:, b],
                              None if normal is None else normal[:, b])
            for j in range(ix.shape[1]):
                for k in range(iz.shape[1]):
                    weight = xp.asarray(wx[:,j]*wz[:,k]).reshape((-1,1,1,1,1,1))
                    result[:, :, b] += self._table[ix[:,j],iz[:,k],:,b]*weight
        return result

    def _optics(self, p, local, angles):
        xp = self.backend.xp
        f0 = self._f0(p)
        tensor = local[..., :9].reshape(*local.shape[:-1],3,3)
        if f0 is not None:
            elastic = xp.einsum("rm...e,re->rm...",local[...,9:],xp.asarray(f0))
            tensor = tensor + elastic[..., None, None]*xp.eye(3)
        rot = xp.asarray(_rotations(angles))
        inc, rev = p._fields(self.region.layer, np.array([-self.region.origin_A[2]]), paths=True)
        field_out = xp.einsum("rbuq,mqi->rmbui",rev[0],rot)
        field_in = xp.einsum("avq,mqj->mavj",inc[0],rot)
        projected = xp.einsum("rmbui,rmbauvij,mavj->rmbauv",field_out,tensor,field_in,optimize=True)
        origin = xp.exp(-1j*(xp.asarray(p.q_lab_Ainv[:, :2]) @ xp.asarray(self.region.origin_A[:2])))
        return projected*origin[:,None,None,None,None,None]

    def _lattice(self, p, angles, domain):
        xp = self.backend.xp
        origin, cell, counts = self._domain_geometry(domain)
        _, ho, hi = self._slopes(p)
        hz = ho[:,None,:,None,:,None]+hi[None,None,None,:,None,:]
        rot = _rotations(angles)
        qxy = xp.asarray(p.q_lab_Ainv[:, :2])
        def phase(vector):
            xy = qxy @ xp.asarray((rot@vector)[:, :2]).T
            return -1j*(xy[...,None,None,None,None]+hz*vector[2])
        anchor = phase(origin)
        shape = 1.
        for axis, number in enumerate(counts):
            if number > 1:
                z = phase(cell[:, axis])
                flip = z.real > 0
                shape = shape * _attenuated_repeat(xp,xp.where(flip,-z,z),number)
                anchor = anchor + xp.where(flip,(number-1)*z,0.)
        return xp.exp(anchor)*shape

    def _explicit_paths(self, p, angles, domain):
        # Use independently anchored compact solves when local phases would be
        # poorly scaled or the motif anchor is outside the host.
        xp = self.backend.xp
        if self.region.uniform_cell is not None:
            region = self.region
            local = region._offsets @ region.rotation
            tensors = region.rotation.T @ self._contrast @ region.rotation
            from .oop import _blocked_paths

            placed = ScatteringRegion(
                region.layer, local, tensors, origin_A=region.origin_A, rotation=region.rotation,
                occupancy=region._occupancy, elastic_terms=dict(self._terms),
                elastic_reference_Ainv=self._reference, uniform_cell=region.uniform_cell,
            )
            object.__setattr__(placed, "domain", domain)
            return _blocked_paths(p, (placed,), np.eye(3)[None], angles, harmonic=False)[0].swapaxes(0, 1)
        dynamic = self._f0(p)
        if dynamic is not None:
            weights = np.column_stack([weight for _, weight in self._terms])
        paths = []
        for iray, ray in enumerate(p.k_out):
            pp = self._plan(ray)
            changes = 0 if dynamic is None else (weights@dynamic[iray])[:,None,None]*np.eye(3)
            tensors = self._contrast + changes
            ray_paths = []
            for r in _rotations(angles):
                pose = r @ self.region.rotation
                g = ScatteringRegion(self.region.layer, self._local @ self.region.rotation,
                                     self.region.rotation.T @ tensors @ self.region.rotation,
                                     rotation=pose, origin_A=self.region.origin_A,
                                     occupancy=self.region._occupancy)
                object.__setattr__(g, "domain", domain)
                ray_paths.append(pp.jones(g,return_paths=True)[0])
            paths.append(xp.stack(ray_paths))
        return xp.stack(paths)

    def _channels(self, p, fields, coherency, analyzer):
        if (fields is None) == (coherency is None):
            raise ValueError("provide exactly one of fields or coherency")
        if fields is not None:
            incoming = (polarization_vectors(p.k_in,fields) @ p.incoming_basis.T)[:,None,:]
        else:
            density = p.incoming_basis @ coherency_matrices(p.k_in,coherency) @ p.incoming_basis.T
            values, vectors = np.linalg.eigh(density)
            incoming = vectors.swapaxes(-1,-2)*np.sqrt(np.maximum(0,values))[...,None]
        selection = analyzer_reference(analyzer)
        if selection is None or (isinstance(selection, str) and selection == "surface"):
            projection = np.broadcast_to(np.eye(2), (len(p.valid), 2, 2))
        else:
            basis, _ = outgoing_analyzers(p.k_in, p.k_out, selection, default="surface")
            projection = basis @ p.outgoing_basis.swapaxes(-1, -2)
        return self.backend.xp.asarray(incoming), self.backend.xp.asarray(projection)

    def _dense(self, paths, w, inc, rev):
        xp = self.backend.xp
        signal = xp.einsum("rcb,rmba,eka->rmcek",rev,paths.sum(axis=(-2,-1)),inc,optimize=True)
        power = abs(signal)**2
        if w.ndim == 3:
            return xp.einsum("drm,rmcek->drce", w, power)
        return xp.einsum("rm,rmcek->rce", w, power)

    def _exact(self,p,angles,w,domain,channels,return_paths):
        xp = self.backend.xp
        inc, rev = channels
        stable = self.region.uniform_cell is None and self._check_depths(p,domain)
        resident = 0 if self._table is None else self._table.nbytes
        per_spin = self._form_bytes()
        available = self._workspace()-resident
        # The output requested by the caller is separate from trial workspace.
        # Tile both axes when the direct audit or a fallback outgrows the trial.
        rays = max(1,available//(per_spin*len(angles)))
        multi = w.ndim == 3
        prefix = (len(w),) if multi else ()
        powers, path_tiles = [], []
        for start in range(0,len(p.valid),rays):
            ids = slice(start,start+rays)
            part = p if len(p.valid) <= rays else self._plan(p.k_out[ids])
            block = max(1,available//(per_spin*len(part.valid)))
            total = xp.zeros((*prefix,len(part.valid),2,len(inc)),dtype=xp.float64)
            pieces = []
            for m in range(0,len(angles),block):
                spins = angles[m:m+block]
                if stable:
                    current = self._form(part,spins)
                    paths = self._optics(part,current,spins)*self._lattice(part,spins,domain)
                else:
                    paths = self._explicit_paths(part,spins,domain)
                total += self._dense(paths,w[...,ids,m:m+block],inc,rev[ids])
                if return_paths:
                    pieces.append(paths)
            powers.append(total)
            if return_paths:
                path_tiles.append(xp.concatenate(pieces,axis=1))
        return xp.concatenate(powers, axis=int(multi)), xp.concatenate(path_tiles) if return_paths else None, 0., "direct"

    def _cached_power(self, p, angles, w, domain, optics, inc, rev):
        xp = self.backend.xp
        order = optics.shape[1]
        n = len(p.valid)
        input_host = self.backend.to_host(inc)
        output_host = self.backend.to_host(rev)
        reduce = (inc.shape[1] == 1 and np.all(np.count_nonzero(input_host[:, 0, :], axis=1) == 1)
                  and np.array_equal(output_host, np.broadcast_to(np.eye(2), output_host.shape)))
        if reduce:
            b = np.repeat(np.arange(2), len(inc))
            a = np.tile(np.argmax(abs(input_host[:, 0, :]), axis=1), 2)
            optical = optics[:, :, b, a, :, :].reshape(n, order, -1, 4)
            optical *= inc[xp.asarray(np.tile(np.arange(len(inc)), 2)), 0, xp.asarray(a)][None, None, :, None]
            paths, streams = 4, len(b)
        else:
            optical = xp.einsum("rcb,rmbauv,eka->rmcekbauv", rev, optics, inc, optimize=True)
            optical = optical.reshape(n, order, -1, 16)
            paths, streams = 16, 1
        key = (
            self.backend.name, self.backend.device, "complex128", order, self._index,
            p.energy_eV, _array_identity(p.k_in), _array_identity(p.k_out), _array_identity(p.valid),
            tuple((layer.name, layer.thickness_nm, _array_identity(layer.permittivity(p.energy_eV)))
                  for layer in p.stack.layers),
            _array_identity(self.region.origin_A), _array_identity(self.region.rotation),
            _array_identity(self.region._offsets), None if domain is None else (
                _array_identity(domain.origin_A), _array_identity(domain.repeats),
                _array_identity(domain.repeat_vectors_A)),
            _array_identity(angles), _array_identity(self.backend.to_host(w)),
            _array_identity(input_host), _array_identity(output_host), paths,
        )
        size = 16 * n * _short_grid_size(order) * streams * paths**2
        resident = 0 if self._table is None else self._table.nbytes
        work = self._workspace() - resident - optics.nbytes - optical.nbytes
        if size + 16 * n * len(angles) * 16 + 3 * optical.nbytes > work:
            raise MemoryError("cached contraction exceeds the workspace")

        def build():
            lattice = xp.broadcast_to(self._lattice(p, angles, domain), (n, len(angles), 2, 2, 2, 2))
            if reduce:
                lattice = lattice[:, :, b, a, :, :].reshape(n, len(angles), streams, paths)
            else:
                lattice = lattice.reshape(n, len(angles), streams, paths)
            moments = _short_moments(xp, lattice, angles, w, order, work)
            self.backend.synchronize()
            return moments

        h = self.lattice_cache._get(key, size, build)
        result = _contract_short_grid(xp, optical, h)
        output = result.power.reshape(n, 2, len(inc), inc.shape[1])
        return output.sum(axis=-1), result.imaginary_peak

    def _evaluate(self, p, angles, w, domain, channels, recipe, return_paths=False):
        xp = self.backend.xp
        inc, rev = channels
        if recipe == "direct" or self.region.uniform_cell is not None or not self._check_depths(p,domain):
            return self._exact(p,angles,w,domain,channels,return_paths)
        sampled = self._interpolate(p)
        n = self._spins
        modes = np.arange(-(n//2),n//2+1)
        coeff = xp.fft.fftshift(xp.fft.fft(sampled.reshape(len(p.valid),n,-1,1),axis=1),axes=1)/n
        # Lab tensor rotation adds two signed modes at either end of the
        # local form spectrum. Contract fields before dense reconstruction.
        target = _grid(n+4)
        local = _synthesize(xp,coeff,modes,target).reshape(len(p.valid),len(target),*sampled.shape[2:])
        optics = self._optics(p,local,target)
        if recipe == "harmonic_cached" and self.lattice_cache is not None:
            try:
                power, imaginary = self._cached_power(p, angles, w, domain, optics, inc, rev)
            except MemoryError:
                pass
            else:
                return power, None, imaginary, recipe
        if recipe == "harmonic_cached":
            recipe = "harmonic"
        lattice = self._lattice(p, angles, domain)
        if recipe == "sparse":
            coeff = xp.fft.fftshift(xp.fft.fft(optics.reshape(len(p.valid),len(target),16,1),axis=1),axes=1)/len(target)
            signed = np.arange(-(len(target)//2),len(target)//2+1)
            phase = _synthesize(xp,coeff,signed,angles).reshape(len(p.valid),len(angles),2,2,2,2)
            return self._dense(phase*lattice,w,inc,rev), None, 0., recipe
        opt = xp.einsum("rcb,rmbauv,eka->rmcekbauv",rev,optics,inc,optimize=True)
        streams = opt.shape[2:5]
        opt = opt.reshape(len(p.valid),len(target),-1,16)
        lat = xp.broadcast_to(lattice,(len(p.valid),len(angles),2,2,2,2)).reshape(len(p.valid),len(angles),1,16)
        lat = xp.broadcast_to(lat,(len(p.valid),len(angles),opt.shape[2],16))
        result = path_pair_intensity(opt,lat,angles,weights=w,backend=self.backend.name,
                                     device=self.backend.device,workspace_bytes=p.trial_workspace_bytes)
        return result.power.reshape(len(p.valid),*streams).sum(axis=-1), None, result.imaginary_peak, recipe

    def prepare_quadrature(self, texture=None, *, density_bandwidth=None, minimum_width_rad=None, start_rad=0.,
                           positional_tolerance=1e-6, initial_nodes=None, max_nodes=4097,
                           domain=None, fields=None, coherency=None, analyzer_basis=None):
        """Verify and freeze a direct continuous angular integral for exact input reuse.

        The snapshot retains the accepted weights, shifted audit and optical
        input selection. It will replay the captured density values even if
        an input callback later changes. Call this method again for a changed
        response, domain, density or analyzer. Raises AzimuthConvergenceError
        if the independent positional check cannot resolve within max_nodes.
        """
        return _average(self, texture, density_bandwidth=density_bandwidth, minimum_width_rad=minimum_width_rad,
                        start_rad=start_rad, positional_tolerance=positional_tolerance, optical_tolerance=1e-6,
                        initial_nodes=initial_nodes, max_nodes=max_nodes, recipe="direct", domain=domain,
                        fields=fields, coherency=coherency, analyzer_basis=analyzer_basis, capture=True)

    def average(self, texture=None, *, density_bandwidth=None, minimum_width_rad=None, start_rad=0.,
                positional_tolerance=1e-6, optical_tolerance=1e-6, initial_nodes=None, max_nodes=4097,
                recipe="direct", domain=None, fields=None, coherency=None, analyzer_basis=None):
        """Average a continuous density of independent rotations about laboratory +Z.

        None or a positive scalar specifies a uniform 2D powder. A deterministic
        callable receives laboratory azimuths in [0, 2π), in radians, and
        returns finite nonnegative density values. Its mass is normalized on
        every grid. Declare its maximum Fourier order with density_bandwidth
        or the narrowest feature with minimum_width_rad. The incident field
        and the analyzer stay fixed in the laboratory.

        Staggered grids compare exact optical powers at every live ray before
        checking any sampled optics. Tolerances are empirical peak-relative
        errors per analyzer and incident state. max_nodes caps each grid.
        AzimuthConvergenceError carries the history if the cap is insufficient.
        Power uses (ray, analyzer, incident state), in electron². Pixels are
        evaluated at the rays of this plan, with no area quadrature.
        """
        return _average(self, texture, density_bandwidth=density_bandwidth, minimum_width_rad=minimum_width_rad,
                        start_rad=start_rad, positional_tolerance=positional_tolerance,
                        optical_tolerance=optical_tolerance, initial_nodes=initial_nodes, max_nodes=max_nodes,
                        recipe=recipe, domain=domain, fields=fields, coherency=coherency, analyzer_basis=analyzer_basis)

    def run(self, azimuth_rad, *, weights=None, domain=None, fields=None, coherency=None, analyzer_basis=None,
            recipe="direct", tolerance=None, check_rays=None, return_paths=False):
        """Average a finite population at the supplied angular nodes and weights.

        Domains retain coherent path phases. Weights can be common or one row
        per detector ray. Power axes are (ray, analyzer, incident state).
        ``direct`` uses exact motif phases on every requested node. Sampled modes
        require a peak-relative tolerance and independent same-grid ray checks.
        Default checks include up to nine spread points and coordinate extrema.
        Supply ``check_rays`` for a denser audit. The audit does not prove convergence
        between rays or of the supplied azimuth quadrature. An unsupported tile,
        over-budget check, or unavailable table falls back to exact evaluation.
        ``harmonic`` reduces sampled power only. Requesting complex paths selects
        exact reconstruction with trailing axes (azimuth,b,a,u,v).
        harmonic_cached uses an explicitly supplied LatticeMomentCache and
        checks the interpolant against direct power like other sampled modes.
        """
        return self._run(azimuth_rad, weights=weights, domain=domain, fields=fields, coherency=coherency,
                         analyzer_basis=analyzer_basis, recipe=recipe, tolerance=tolerance, check_rays=check_rays,
                         return_paths=return_paths)

    def run_populations(self, azimuth_rad, weight_rows, *, domain=None, fields=None, coherency=None,
                        analyzer_basis=None, reduction="stream"):
        """Evaluate shared finite spin nodes once for independently weighted populations.

        Supply weights in (distribution, spin) or (distribution, ray, spin)
        order. Power uses (distribution, ray, analyzer, incident state).
        Each row has its own normalization and angular convergence contract.
        Stream controls workspace. Dense retains the complete node paths before
        combining independent populations with a final weight contraction.
        """
        angles = real_array(azimuth_rad, "azimuth_rad")
        weights = real_array(weight_rows, "weight_rows")
        if angles.ndim != 1 or not len(angles) or weights.ndim not in (2, 3) or not len(weights):
            raise ValueError("supply increasing population axes and one or more weight rows")
        if reduction not in ("stream", "dense"):
            raise ValueError("population reduction must be stream or dense")
        domain = self.region.domain if domain is None else domain
        xp = self.backend.xp
        valid = np.flatnonzero(self.plan.valid)
        with self.backend.context():
            channels = self._channels(self.plan, fields, coherency, analyzer_basis)
            shape = (len(self.plan.valid), len(angles))
            w = xp.stack([xp.broadcast_to(_normalize_weights(xp, row, *shape), shape)
                          for row in weights])
            power = xp.full((len(w), len(self.plan.valid), 2, len(channels[0])), xp.nan)
            if len(valid):
                p = self.plan if len(valid) == len(self.plan.valid) else self._plan(self.plan.k_out[valid])
                inc, rev = channels
                native_ids = xp.asarray(valid)
                live = w[:, native_ids]
                project = inc, rev[native_ids]
                if reduction == "dense":
                    _, paths, _, _ = self._exact(p, angles, live[:1], domain, project, True)
                    power[:, native_ids] = self._dense(paths, live, *project)
                else:
                    power[:, native_ids], _, _, _ = self._exact(p, angles, live, domain, project, False)
        return AzimuthResult(power, None, dict(requested=reduction, executed="direct",
            angular_measure="finite", distributions=len(w), rays=len(self.plan.valid), spin_nodes=len(angles)))

    def response_sequence_scope(self, azimuth_rad, base, edits, coefficients, *,
                                weights=None, fields=None, coherency=None, analyzer_basis=None):
        """Fingerprint ordered inputs for an exact finite-population power sequence."""
        def digest_optional(value):
            return None if value is None else _array_identity(np.asarray(value))

        angles = real_array(azimuth_rad, "azimuth_rad")
        with self.backend.context():
            normalized = _normalize_weights(self.backend.xp, weights, len(self.plan.valid), len(angles))
            host_weights = self.backend.to_host(normalized)
        geometry = stable_digest({
            "plan": self.plan.jones_recipe_scope(self.region), "angles": digest_optional(angles),
            "weights": digest_optional(host_weights), "fields": digest_optional(fields),
            "coherency": digest_optional(coherency), "analyzer": digest_optional(analyzer_reference(analyzer_basis)),
        })
        response = stable_digest({
            "base": digest_optional(np.asarray(base, dtype=complex)), "deltas": digest_optional(np.asarray(edits, dtype=complex)),
            "edits": digest_optional(real_array(coefficients, "coefficients")),
            "elastic": [(k, _array_identity(w)) for k, w in self._terms], "elastic_reference": self._reference,
        })
        return recipe_scope(self.backend.name, {
            "device": self.backend.device, "precision": "complex128",
            "workspace_bytes": self.plan.trial_workspace_bytes, "phase_cache": False,
        }, "azimuth_response_sequence_power", geometry, response)

    def _response_amplitude_basis(self, base_plan, base, edits, angles, options, inc, rev):
        xp = self.backend.xp

        def amplitudes(plan):
            paths = plan.run(angles, return_paths=True, **options).paths
            return xp.einsum("rcb,rmba,eka->rmcek", rev, paths.sum(axis=(-1, -2)), inc)

        constant = amplitudes(base_plan)
        perturbations = [amplitudes(self.with_response(base+delta))-constant for delta in edits]
        return xp.stack([constant, *perturbations], axis=-1)

    def run_response_sequence(self, azimuth_rad, base, edits, coefficients, *, weights=None,
                              fields=None, coherency=None, analyzer_basis=None,
                              recipe="direct_edits", recipe_registry=None):
        """Return powers for base plus a real linear combination of local tensor edits.

        Holds the stack, geometry, elastic response, polarization, and finite
        angular population fixed. The output axes are edit, ray, analyzer and
        incident state. Explicit angular weights carry no continuum claim.
        """
        angles = real_array(azimuth_rad, "azimuth_rad").copy()
        coefficients = real_array(coefficients, "coefficients").copy()
        if angles.ndim != 1 or not len(angles) or coefficients.ndim != 2 or not len(coefficients):
            raise ValueError("supply a nonempty angular vector and a nonempty coefficient matrix")
        base = np.array(base, dtype=complex, copy=True)
        edits = np.array(edits, dtype=complex, copy=True)
        if (edits.shape != (coefficients.shape[1], *base.shape) or not len(edits)
                or not np.isfinite(base).all() or not np.isfinite(edits).all()):
            raise ValueError("each finite response edit must have the base tensor shape")
        if base.ndim == 3 and not np.allclose(edits, edits.swapaxes(-1, -2), rtol=0, atol=1e-13):
            raise ValueError("each response edit must be symmetric")
        fields = None if fields is None else np.array(fields, copy=True)
        coherency = None if coherency is None else np.array(coherency, copy=True)
        if analyzer_basis is not None and not isinstance(analyzer_basis, str):
            analyzer_basis = np.array(analyzer_basis, copy=True)
        prep = self.with_response(base)
        with self.backend.context():
            xp = self.backend.xp
            weights = None if weights is None else xp.array(weights, copy=True)
            admission = {}
            if recipe == "auto":
                scope = self.response_sequence_scope(
                    angles, base, edits, coefficients, weights=weights, fields=fields,
                    coherency=coherency, analyzer_basis=analyzer_basis,
                )
                recipe = read_workflow_recipe(recipe_registry, scope, allowed={"angular_gram"}, default="direct_edits",
                                              medium=self.backend, tuning={}, cuda_family="H", cuda_admission=admission)
            if recipe not in ("direct_edits", "angular_gram"):
                raise ValueError("unknown response sequence recipe")
            analyzer_basis = analyzer_reference(analyzer_basis)
            w = _normalize_weights(xp, weights, len(self.plan.valid), len(angles))
            inc, rev = self._channels(self.plan, fields, coherency, analyzer_basis)
            options = dict(weights=weights, fields=fields, coherency=coherency, analyzer_basis=analyzer_basis)
            requested = recipe
            n = len(edits) + 1
            # Paths, projected basis, and the contraction have separate live arrays.
            trial_bytes = 16*len(self.plan.valid)*(len(angles)*(48+8*len(inc)*inc.shape[1]*n)
                                                    + 4*len(inc)*n*n)
            usable, reason = working_space(self.backend, self.plan.trial_workspace_bytes, budget=admission.get("budget"))
            if recipe == "angular_gram" and self.plan.valid.any() and trial_bytes <= usable:
                try:
                    basis = self._response_amplitude_basis(prep, base, edits, angles, options, inc, rev)
                    gram = xp.einsum("rmceki,rmcekj,rm->rceij", basis.conj(), basis,
                                     xp.broadcast_to(w, (len(self.plan.valid), len(angles))), optimize=True)
                    axis = xp.asarray(np.column_stack([np.ones(len(coefficients)), coefficients]))
                    power = xp.einsum("ti,rceij,tj->trce", axis, gram, axis, optimize=True)
                    valid = xp.asarray(self.plan.valid)
                    peak = float(xp.max(abs(power[:, valid])))
                    if (float(xp.max(abs(power[:, valid].imag))) <= 1e-11*peak
                            and float(xp.min(power[:, valid].real)) >= -1e-11*peak):
                        return AzimuthResult(xp.maximum(power.real, 0.), None,
                                             {"requested": requested, "executed": recipe, "trial_bytes": trial_bytes,
                                              "effective_workspace_bytes": usable, "workspace_limit": reason})
                except Exception as error:
                    if not isinstance(error, MemoryError) and not cuda_allocation_failure(self.backend, error):
                        raise
            power = xp.stack([self.with_response(base + np.tensordot(row, edits, axes=1)).run(
                angles, **options,
            ).power for row in coefficients])
            return AzimuthResult(power, None, {"requested": requested, "executed": "direct_edits",
                                                "trial_bytes": trial_bytes, "effective_workspace_bytes": usable,
                                                "workspace_limit": reason})

    def _run(self, azimuth_rad, *, weights=None, domain=None, fields=None, coherency=None, analyzer_basis=None,
             recipe="direct", tolerance=None, check_rays=None, return_paths=False, audit_reference=None):
        angles = real_array(azimuth_rad,"azimuth_rad")
        if angles.ndim != 1 or not len(angles):
            raise ValueError("azimuth_rad must be a nonempty vector")
        if recipe not in ("direct","sparse","harmonic","harmonic_cached","auto"):
            raise ValueError("unknown azimuth recipe")
        if domain is None:
            domain = self.region.domain
        elif not isinstance(domain,FiniteDomain):
            raise TypeError("domain must be a FiniteDomain")
        if recipe in ("sparse","harmonic","harmonic_cached"):
            tolerance = float(real_array(tolerance,"tolerance"))
            if tolerance < 0:
                raise ValueError("tolerance must be nonnegative")
        if check_rays is not None:
            raw_checks = np.asarray(check_rays)
            if (raw_checks.ndim != 1 or not raw_checks.size or raw_checks.dtype.kind not in "iu"
                    or np.any(raw_checks < 0) or np.any(raw_checks >= len(self.plan.valid))):
                raise ValueError("check_rays must identify detector ray indices")
        use = recipe if recipe in ("sparse","harmonic","harmonic_cached") and not return_paths else "direct"
        reasons = {}
        if return_paths and recipe in ("sparse","harmonic","harmonic_cached"):
            reasons["complex output"] = 0
        xp = self.backend.xp
        valid = np.flatnonzero(self.plan.valid)
        cold = self._table is None
        counts = {}
        with self.backend.context():
            w = _normalize_weights(xp,weights,len(self.plan.valid),len(angles))
            w = xp.broadcast_to(w,(len(self.plan.valid),len(angles)))
            inc, rev = self._channels(self.plan,fields,coherency,analyzer_basis)
            power = xp.full((len(self.plan.valid),2,len(inc)),xp.nan)
            paths = (xp.full((len(self.plan.valid),len(angles),2,2,2,2),xp.nan,dtype=xp.complex128)
                     if return_paths else None)
            observed = imag = 0.
            checks = 0
            resource = (MemoryError, ArithmeticError)
            if self.backend.name == "cupy":
                resource += (xp.cuda.memory.OutOfMemoryError,)
            if audit_reference is not None and len(valid):
                audit_host = np.asarray(audit_reference)
                audit_peak = xp.asarray(abs(audit_host[valid]).max(axis=0))
            if use != "direct" and self.region.uniform_cell is not None:
                use = "direct"
                reasons["uniform cell uses exact spin-dependent paths"] = len(valid)
            if use != "direct" and len(valid) and self._u is None:
                use = "direct"
                reasons["no optical directions"] = len(valid)
            if use != "direct" and len(valid):
                try:
                    self._build()
                except resource as exc:
                    use = "direct"
                    reasons[type(exc).__name__] = len(valid)
            # Check actual sparse output at the supplied positional nodes.
            tile = self._tile(angles,use)
            for start in range(0,len(valid),tile):
                ids = valid[start:start+tile]
                p = self._plan(self.plan.k_out[ids])
                arm = use
                uv = p.k_out[:,1:]
                if arm != "direct" and (np.any(p.k_out[:,0] <= 0) or
                    np.any(uv < np.array([self._u[0],self._v[0]])-2e-15) or
                    np.any(uv > np.array([self._u[-1],self._v[-1]])+2e-15)):
                    arm = "direct"
                    reasons["outside optical support"] = reasons.get("outside optical support",0)+len(ids)
                if arm == "direct":
                    values, pp, residue, actual = self._evaluate(p,angles,w[ids],domain,(inc,rev[ids]),arm,return_paths)
                else:
                    try:
                        values, pp, residue, actual = self._evaluate(p,angles,w[ids],domain,(inc,rev[ids]),arm)
                    except resource as exc:
                        actual, values = "direct", None
                        reason = type(exc).__name__
                    else:
                        reason = "unstable local phase anchor"
                    if arm == "harmonic_cached" and actual == "harmonic":
                        key = "lattice cache unavailable"
                        reasons[key] = reasons.get(key, 0) + len(ids)
                    if actual != "direct":
                        test = (np.unique(np.r_[np.linspace(0,len(ids)-1,min(9,len(ids)),dtype=int),
                                                np.argmin(uv,axis=0),np.argmax(uv,axis=0)])
                                if check_rays is None else np.flatnonzero(np.isin(ids,raw_checks)))
                        if audit_reference is not None:
                            delta = abs(values - xp.asarray(audit_host[ids]))
                            scale = xp.where(audit_peak > 0, audit_peak, 1.)
                            errors = xp.where((audit_peak == 0) & (delta != 0), xp.inf, delta / scale)
                            error = float(xp.max(errors))
                            observed = max(observed, error)
                            checks += len(ids)
                        elif len(test):
                            target = self._plan(p.k_out[test])
                            oracle = self._evaluate(target,angles,w[ids[test]],domain,(inc,rev[ids[test]]),"direct")[0]
                            peak = xp.maximum(xp.max(abs(oracle),axis=0),np.finfo(float).tiny)
                            error = float(xp.max(abs(values[test]-oracle)/peak))
                            observed = max(observed,error)
                            checks += len(test)
                        else:
                            error = np.inf
                        if not np.isfinite(error) or error > tolerance:
                            actual, values, reason = "direct", None, "independent ray check exceeded tolerance"
                    if actual == "direct":
                        reasons[reason] = reasons.get(reason,0)+len(ids)
                        if values is None:
                            values, pp, residue, actual = self._evaluate(p,angles,w[ids],domain,(inc,rev[ids]),actual)
                power[ids] = values
                if paths is not None:
                    paths[ids] = pp
                counts[actual] = counts.get(actual,0)+len(ids)
                imag = max(imag,residue)
        self._uses += 1
        return AzimuthResult(power,paths,{
            "requested_recipe":recipe,"executed_rays":counts,"fallbacks":reasons,
            "angular_mode":"population","angular_nodes":len(angles),"optical_nodes":None if self._u is None else
            (len(self._u),len(self._v),self._spins),"coordinates":self._coordinates,
            "checked_rays":checks,"peak_channel_error":observed if checks and np.isfinite(observed) else None,
            "optical_estimator_nonfinite":not np.isfinite(observed),
            "lattice_cache":None if self.lattice_cache is None else self.lattice_cache.info(),
            "imaginary_peak":imag,"table_bytes":0 if self._table is None else self._table.nbytes,
            "table_builds":self._builds,"uses":self._uses,"cold":cold,
            "backend":self.backend.name,"device":self.backend.device,
        })
