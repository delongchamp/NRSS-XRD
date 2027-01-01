"""Exact workload dispatch for statistical and finite texture observables."""

from hashlib import sha256

import numpy as np

from .cuda_memory import cuda_allocation_failure
from .qualification import recipe_scope, stable_digest
from .qualified_recipes import read_workflow_recipe


SP2_ARMS = {
    "ANGLE": ("dense_reference", "pose_reuse"),
    "SPARSE": ("dense_reference", "sparse_harmonics"),
    "JOINT": ("dense_reference", "joint_strip"),
    "CBOX": ("box_pair", "box_fast"),
    "CGAU": ("gaussian_pair", "gaussian_fast"),
    "CEXP": ("exponential_pair", "exponential_fast"),
    "CDWB": ("path_overlap", "path_fast"),
    "CEDIT": ("window_replay", "window_prepared"),
    "CMIX": ("termination_loop", "termination_batch"),
}


def array_identity(value):
    """Hash the shape, dtype and order of a canonical array representation."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    array = np.asarray(value)
    dtype = array.dtype.newbyteorder("<")
    return (array.shape, dtype.str, sha256(np.ascontiguousarray(array, dtype=dtype).tobytes()).hexdigest())


def physical_layered(plan, groups):
    """Describe a layered call without process- or device-dependent state."""
    return dict(energy_eV=plan.energy_eV, k_in=array_identity(plan.k_in), k_out=array_identity(plan.k_out),
                layers=[(layer.name, layer.thickness_nm, array_identity(layer.permittivity(plan.energy_eV)))
                        for layer in plan.stack.layers],
                groups=[[
                    dict(layer=region.layer, position=array_identity(region._positions), domain=region._domain_identity(),
                         rotation=array_identity(region.rotation), tensor=array_identity(region._contrast),
                         occupancy=array_identity(region._occupancy), uniform=region._cell_identity(),
                         elastic_reference=region._elastic_reference,
                         elastic=[(key, array_identity(weight)) for key, weight in region._elastic_terms])
                    for region in group
                ] for group in groups])


def workflow_scope(family, medium, workspace, physical, *, tuning=None):
    """Identify a single exact physical observable on one installed runtime."""
    options = dict(device=medium.device, precision="complex128", workspace_bytes=workspace, phase_cache=False)
    return recipe_scope(medium.name, options, family, stable_digest(physical), tuning)


def workflow_method(family, medium, workspace, physical, method, registry, *, tuning=None):
    """Resolve a forced method or the existing certified recipe and baseline."""
    baseline, candidate = SP2_ARMS[family]
    selected = method
    if method == "auto":
        selected = baseline
        if registry is not None:
            scope = workflow_scope(family, medium, workspace, physical(), tuning=tuning)
            effective = {"trial_workspace_bytes": workspace, **(tuning or {})}
            certified = {}
            selected = read_workflow_recipe(registry, scope, allowed={baseline, candidate}, default=baseline,
                                            medium=medium, tuning=certified, cuda_family=family,
                                            cuda_ceilings=effective)
            if medium.name == "cupy" and certified != effective:
                selected = baseline
    return selected


def workflow_call(family, medium, workspace, physical, method, registry, execute, *, tuning=None):
    """Execute a forced route or, for an eligible auto request, its certified recipe."""
    baseline, _ = SP2_ARMS[family]
    selected = workflow_method(family, medium, workspace, physical, method, registry, tuning=tuning)
    try:
        return execute(selected)
    except (ArithmeticError, MemoryError, RuntimeError) as error:
        if method != "auto" or selected == baseline or not cuda_allocation_failure(medium, error):
            raise
    with medium.context():
        medium.synchronize()
        medium.xp.get_default_memory_pool().free_all_blocks()
    return execute(baseline)
