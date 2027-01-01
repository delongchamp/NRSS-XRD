"""Public finite-pose DWBA paths and depth populations."""

from time import perf_counter

import numpy as np

from .conventions import real_array
from .ensemble import probabilities
from .oop import _angular_data, _blocked_paths, _jones, _uniform_bounds
from .polarization import polarization_vectors
from .sp2_dispatch import array_identity, physical_layered, workflow_call


def finite_pose_inputs(plan, regions, rules, fields, analyzer_basis, *, depths=None, masses=None, density=None):
    return dict(layered=physical_layered(plan, [(region,) for region in regions]),
                rules=[dict(poles=array_identity(rule.poles), rotations=array_identity(rule.rotations),
                            spin=array_identity(rule.spin_rad), measure=array_identity(rule.node_measure)) for rule in rules],
                fields=array_identity(fields), analyzer=array_identity(analyzer_basis), depths=array_identity(depths),
                masses=array_identity(masses), density=array_identity(density))


def layered_pose_paths(plan, region, rule, *, fields, analyzer_basis=None, pole_block=8,
                       method="auto", recipe_registry=None):
    """Return ordered complex DWBA paths and pure-state powers on fixed poses."""
    physical = lambda: finite_pose_inputs(plan, [region], [rule], fields, analyzer_basis)
    return workflow_call("SPARSE", plan.backend, plan.trial_workspace_bytes, physical, method, recipe_registry,
                         lambda route: _pose_paths(plan, region, rule, fields, analyzer_basis, pole_block, route),
                         tuning={"pole_block": pole_block})


def _pose_paths(plan, region, rule, fields, analyzer_basis, pole_block, method):
    if method not in ("dense_reference", "sparse_harmonics"):
        raise ValueError("unknown finite path recipe")
    per_tile = _block_width(plan, region, rule, pole_block)
    medium = plan.backend
    xp = medium.xp
    basis = polarization_vectors(plan.k_in, fields) @ plan.incoming_basis.T
    with medium.context():
        tiles = []
        for start in range(0, len(rule.poles), per_tile):
            poses = rule.rotations[start:start+per_tile]
            paths = _blocked_paths(plan, (region,), poses, rule.spin_rad, sparse=method == "sparse_harmonics")
            if paths is None:
                raise ArithmeticError("fixed pole factorization is unsupported at this attenuation")
            tiles.append(paths)
        paths = xp.concatenate(tiles, axis=0)
        powers = abs(_jones(plan, paths, analyzer_basis) @ xp.asarray(basis).T)**2
        medium.synchronize()
        return medium.to_host(paths), medium.to_host(powers), _work(method, plan, rule, per_tile)


def _work(method, plan, rule, block):
    return dict(executed=method, imaginary_peak=0., pole_block=block,
                ray_pose_evaluations=len(rule.poles)*len(rule.spin_rad)*len(plan.valid))


def _block_width(plan, region, rule, pole_block):
    if type(pole_block) is not int or pole_block < 1 or not plan.valid.all():
        raise ValueError("give a positive pole block and supported outgoing rays")
    per_pole = 16*len(plan.valid)*(256*region.motif_size + (64+2*region.motif_size)*len(rule.spin_rad))
    block = min(pole_block, plan.trial_workspace_bytes//per_pole)
    if block < 1:
        raise MemoryError("finite pose workspace cannot fit one pole at these rays and spin order")
    return block


def layered_depth_powder(plan, region, rule, depths_A, weights, *, fields, analyzer_basis=None,
                         pole_block=8, density=(16., 0., 0.), method="auto", recipe_registry=None,
                         audit_signed=False):
    """Return per-depth and mixed powers from shared signed paths.

    depths_A gives ordered absolute depths in Å. The translations preserve
    the registered motif, host and uniform-volume reference.
    """
    physical = lambda: finite_pose_inputs(plan, [region], [rule], fields, analyzer_basis,
                                          depths=depths_A, masses=weights, density=density)
    return workflow_call("ANGLE", plan.backend, plan.trial_workspace_bytes, physical, method, recipe_registry,
                         lambda route: _depth_powder(plan, region, rule, depths_A, weights, fields, analyzer_basis,
                                                     pole_block, density, route, audit_signed),
                         tuning={"pole_block": pole_block})


def layered_chart_powder(plan, regions, rules, depths_A, depth_weights, chart_weights, *, fields,
                         analyzer_basis=None, pole_block=8, density=(16., 0., 0.), method="auto",
                         recipe_registry=None, audit_signed=False):
    """Return ordered chart-by-depth powers, depth mixtures and the chart mixture."""
    regions, rules = tuple(regions), tuple(rules)
    if not regions or len(regions) != len(rules):
        raise ValueError("provide one angle grid per chart")
    masses, _ = probabilities(chart_weights, len(regions))
    physical = lambda: finite_pose_inputs(plan, regions, rules, fields, analyzer_basis, depths=depths_A,
                                          masses=depth_weights, density=density) | {"chart_weights": masses.tolist()}

    def execute(selected):
        outputs = [_depth_powder(plan, region, rule, depths_A, depth_weights, fields, analyzer_basis,
                                 pole_block, density, selected, audit_signed)
                   for region, rule in zip(regions, rules, strict=True)]
        per_depth, per_chart, details = zip(*outputs, strict=True)
        per_depth, per_chart = np.stack(per_depth), np.stack(per_chart)
        evidence = {}
        if audit_signed:
            # Grids may have different sizes, but their ordered probes use
            # the same protocol and keep chart and depth axes explicit.
            for key in ("J_sp_mean", "signed_paths"):
                evidence[key] = np.stack([part.pop(key) for part in details])
        return per_depth, per_chart, np.einsum("m,mrai->rai", masses, per_chart), dict(
            executed=selected, imaginary_peak=0., chart_work=list(details), **evidence)

    return workflow_call("JOINT", plan.backend, plan.trial_workspace_bytes, physical, method, recipe_registry,
                         execute, tuning={"pole_block": pole_block})


def _depth_powder(plan, region, rule, depths_A, weights, fields, analyzer_basis, pole_block, density, method,
                  audit_signed=False):
    if method not in ("dense_reference", "pose_reuse", "sparse_harmonics", "joint_strip"):
        raise ValueError("unknown depth-powder recipe")
    block = _block_width(plan, region, rule, pole_block)
    if region.uniform_cell is None:
        raise ValueError("the shared-depth path requires a declared uniform-cell geometry")
    depths = real_array(depths_A, "depths_A")
    if depths.ndim != 1 or not len(depths):
        raise ValueError("provide ordered absolute depths")
    probability, _ = probabilities(weights, len(depths))
    shift = depths+region.origin_A[2]
    for offset in (shift.min(), shift.max()):
        _uniform_bounds(plan.stack, region, rule.rotations, depth_shift=float(offset))
    basis = polarization_vectors(plan.k_in, fields) @ plan.incoming_basis.T
    medium = plan.backend
    xp = medium.xp
    angles = rule.density_weights(*density)[0]
    index = tuple(layer.name for layer in plan.stack.layers).index(region.layer)
    reuse = method in ("pose_reuse", "joint_strip")
    sparse = method in ("sparse_harmonics", "joint_strip")
    stage = dict(prepare=0., paths=0., project=0.)
    audit_poles = [0, len(rule.poles)//2, len(rule.poles)-1]
    audit_spins = [0, len(rule.spin_rad)//2, len(rule.spin_rad)-1]
    captured_paths, captured_jones = [], []
    with medium.context():
        started = perf_counter()
        sign = xp.asarray([1., -1.])
        inc = xp.stack([item.depth_wave_number_Ainv[..., index] for item in plan._modes_in])
        rev = xp.stack([item.depth_wave_number_Ainv[:, index] for item in plan._modes_rev], axis=1)
        alpha = (rev[:, :, None, None, None]*sign[None, None, None, :, None]
                 + inc[None, None, :, None, None]*sign[None, None, None, None, :])
        extent = float(abs(alpha.imag).max())*float(abs(shift).max())
        if extent > 500.:
            raise ArithmeticError("signed depth reuse is outside the stable exponential range")
        transforms = xp.exp(1j*xp.asarray(shift)[:, None, None, None, None, None]*alpha)
        angular = _angular_data(plan, rule.spin_rad, True) if reuse else None
        answer = xp.zeros((len(depths), len(plan.valid), 2, len(basis)))
        incident = xp.asarray(basis).T
        stage["prepare"] = perf_counter()-started
        for start in range(0, len(rule.poles), block):
            part = slice(start, start+block)
            now = perf_counter()
            paths = _blocked_paths(plan, (region,), rule.rotations[part], rule.spin_rad, sparse=sparse,
                                   angular=angular, prevalidated=reuse)
            if paths is None:
                raise ArithmeticError("fixed pole factorization is unsupported at this attenuation")
            stage["paths"] += perf_counter()-now
            now = perf_counter()
            probes = [pole-start for pole in audit_poles if start <= pole < start+len(paths)] if audit_signed else []
            path_tile, jones_tile = [], []
            for index, transform in enumerate(transforms):
                signed = paths*transform
                jones = _jones(plan, signed, analyzer_basis)
                if probes:
                    path_tile.append(signed[probes][:, audit_spins])
                    jones_tile.append(jones[probes][:, audit_spins])
                del signed
                power = (abs(jones @ incident)**2).mean(axis=1)
                answer[index] += xp.einsum("p,prai->rai", xp.asarray(angles[part]), power)
            if probes:
                captured_paths.append(xp.stack(path_tile))
                captured_jones.append(xp.stack(jones_tile))
            stage["project"] += perf_counter()-now
        mixture = xp.einsum("d,drai->rai", xp.asarray(probability), answer)
        medium.synchronize()
        details = _work(method, plan, rule, block) | dict(depths_A=depths.tolist(), stage_dispatch_seconds=stage)
        if audit_signed:
            details.update(audit_poles=audit_poles, audit_spins=audit_spins,
                           signed_paths=medium.to_host(xp.concatenate(captured_paths, axis=1)),
                           J_sp_mean=medium.to_host(xp.concatenate(captured_jones, axis=1)))
        return (medium.to_host(answer), medium.to_host(mixture),
                details)
